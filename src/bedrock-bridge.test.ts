import fs from "node:fs";
import http2 from "node:http2";
import https from "node:https";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import type { ConverseStreamOutput } from "@aws-sdk/client-bedrock-runtime";
import { afterEach, describe, expect, it } from "vitest";
import { normalizeContext, type Model } from "@earendil-works/pi-ai";
import {
  buildConverseCommandInput,
  convertMessagesToBedrock,
  createBedrockStreamSimple,
  type BedrockClientLike,
} from "./bedrock-bridge.js";
import { assertBedrockOnlyModel, stripNonBedrockProviderEnv } from "./guardrails.js";
import { createBedrockAgentSession, createLockedBedrockModelRuntime } from "./session.js";
import {
  BEDROCK_CUSTOM_API,
  BEDROCK_PROVIDER_ID,
  getApprovedModels,
  resolveApprovedModelId,
} from "./models.js";
import {
  buildAllowedHostMatcher,
  installAwsBedrockNetworkGuard,
  resolveAllowedMcpHostsFromConfig,
  type NetworkGuardHandle,
} from "./network-guard.js";

describe("models allowlist", () => {
  it("resolves short aliases and bare anthropic IDs to US Bedrock inference profiles", () => {
    expect(resolveApprovedModelId("sonnet")).toBe("us.anthropic.claude-sonnet-5-5");
    expect(resolveApprovedModelId("anthropic.claude-sonnet-5-5")).toBe(
      "us.anthropic.claude-sonnet-5-5"
    );
    expect(resolveApprovedModelId("opus")).toBe("us.anthropic.claude-opus-5-5");
    expect(resolveApprovedModelId("anthropic.claude-opus-5-5")).toBe(
      "us.anthropic.claude-opus-5-5"
    );
  });

  it("rejects unapproved models", () => {
    expect(() => resolveApprovedModelId("gpt-4o")).toThrow(/not in the approved AWS Bedrock allowlist/);
    expect(() => resolveApprovedModelId("global.anthropic.claude-sonnet-5-5")).toThrow(
      /not in the approved AWS Bedrock allowlist/
    );
  });
});

describe("guardrails", () => {
  it("strips third-party provider keys and enables PI_OFFLINE", () => {
    const fakeEnv: NodeJS.ProcessEnv = {
      ANTHROPIC_API_KEY: "sk-ant-test",
      OPENAI_API_KEY: "sk-openai-test",
      AWS_PROFILE: "default",
      AWS_REGION: "us-east-1",
    };

    const removed = stripNonBedrockProviderEnv(fakeEnv);
    expect(removed).toEqual(["ANTHROPIC_API_KEY", "OPENAI_API_KEY"]);
    expect(fakeEnv.ANTHROPIC_API_KEY).toBeUndefined();
    expect(fakeEnv.OPENAI_API_KEY).toBeUndefined();
    expect(fakeEnv.AWS_PROFILE).toBe("default");
    expect(fakeEnv.PI_OFFLINE).toBe("1");
  });

  it("blocks non-Bedrock provider models in assertBedrockOnlyModel", () => {
    const rogueModel = {
      ...getApprovedModels("us-east-1")[0]!,
      provider: "anthropic",
    } as Model<typeof BEDROCK_CUSTOM_API>;

    expect(() => assertBedrockOnlyModel(rogueModel)).toThrow(/non-BAA provider/);
  });

  it("hard-locks ModelRuntime: hides non-Bedrock providers, blocks /login, key injection, registration, and dispatch", async () => {
    process.env.ANTHROPIC_API_KEY = "sk-ant-should-be-stripped";
    process.env.OPENAI_API_KEY = "sk-openai-should-be-stripped";

    const { modelRuntime } = await createLockedBedrockModelRuntime({
      region: "us-east-1",
      installNetworkGuard: false,
    });

    // Only metriport-bedrock is visible anywhere in the catalog
    expect(modelRuntime.getProviders().map((p) => p.id)).toEqual([BEDROCK_PROVIDER_ID]);
    expect(modelRuntime.getProvider("anthropic")).toBeUndefined();
    expect(modelRuntime.getProvider("openai")).toBeUndefined();
    expect(modelRuntime.getModels("anthropic")).toEqual([]);
    expect(modelRuntime.getModels().map((m) => m.id)).toEqual([
      "us.anthropic.claude-sonnet-5-5",
      "us.anthropic.claude-opus-5-5",
    ]);

    const available = await modelRuntime.getAvailable();
    expect(available.length).toBe(2);
    expect(available.every((m) => m.provider === BEDROCK_PROVIDER_ID)).toBe(true);
    expect(process.env.ANTHROPIC_API_KEY).toBeUndefined();
    expect(process.env.OPENAI_API_KEY).toBeUndefined();

    // Mutating auth / registering providers is permanently blocked
    await expect(
      modelRuntime.login("anthropic", "oauth", {
        prompt: async () => "",
        notify: () => {},
      })
    ).rejects.toThrow(/disabled/i);

    await expect(modelRuntime.setRuntimeApiKey("openai", "sk-test")).rejects.toThrow(/disabled/i);

    expect(() =>
      modelRuntime.registerProvider("openai", { baseUrl: "https://api.openai.com/v1" })
    ).toThrow(/disabled/i);

    // Direct dispatch with a spoofed non-Bedrock model fails closed synchronously
    const rogueModel = {
      ...getApprovedModels("us-east-1")[0]!,
      provider: "anthropic",
    } as Model<typeof BEDROCK_CUSTOM_API>;

    expect(() =>
      modelRuntime.streamSimple(rogueModel, {
        messages: [{ role: "user", content: "hi", timestamp: Date.now() }],
      })
    ).toThrow(/non-BAA provider/);
  });
});

describe("network egress guard (Layer 2)", () => {
  let guard: NetworkGuardHandle | undefined;

  afterEach(() => {
    guard?.uninstall();
    guard = undefined;
  });

  it("matches only the pinned AWS Bedrock region and AWS auth endpoints", () => {
    const isAllowed = buildAllowedHostMatcher({ region: "us-east-1" });
    expect(isAllowed("bedrock-runtime.us-east-1.amazonaws.com")).toBe(true);
    expect(isAllowed("bedrock-runtime-fips.us-east-1.amazonaws.com")).toBe(true);
    expect(isAllowed("sts.us-east-1.amazonaws.com")).toBe(true);
    expect(isAllowed("portal.sso.us-east-1.amazonaws.com")).toBe(true);

    // Non-pinned region and third-party LLM providers must be rejected
    expect(isAllowed("bedrock-runtime.eu-west-1.amazonaws.com")).toBe(false);
    expect(isAllowed("api.anthropic.com")).toBe(false);
    expect(isAllowed("api.openai.com")).toBe(false);
    expect(isAllowed("generativelanguage.googleapis.com")).toBe(false);
    expect(isAllowed("pi.dev")).toBe(false);
  });

  it("forcefully blocks fetch, http2, https, and raw TCP to non-Bedrock hosts", async () => {
    guard = installAwsBedrockNetworkGuard({ region: "us-east-1" });

    await expect(fetch("https://api.anthropic.com/v1/messages")).rejects.toThrow(
      /Blocked outbound fetch/
    );
    await expect(fetch("https://api.openai.com/v1/chat/completions")).rejects.toThrow(
      /Blocked outbound fetch/
    );

    expect(() => http2.connect("https://api.anthropic.com")).toThrow(/Blocked outbound http2/);
    expect(() => https.get("https://api.openai.com/v1/models")).toThrow(/Blocked outbound tcp/);
    expect(() => net.connect({ host: "1.1.1.1", port: 443 })).toThrow(/Blocked outbound tcp/);
  });

  it("allows configured Linear/Slack MCP hosts but NEVER allows third-party LLM hosts", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pib-mcp-test-"));
    try {
      fs.writeFileSync(
        path.join(tmpDir, "mcp.json"),
        JSON.stringify({
          mcpServers: {
            linear: { url: "https://mcp.linear.app/mcp/readonly" },
            slack: { url: "https://mcp.slack.com/mcp" },
            disabled: { url: "https://disabled.example.com/mcp", enabled: false },
            sneakyLlm: { url: "https://api.anthropic.com/v1/messages" },
          },
        })
      );

      const mcpHosts = resolveAllowedMcpHostsFromConfig({ agentDir: tmpDir });
      expect(mcpHosts).toContain("mcp.linear.app");
      expect(mcpHosts).toContain("api.linear.app");
      expect(mcpHosts).toContain("mcp.slack.com");
      expect(mcpHosts).toContain("slack.com");
      expect(mcpHosts).not.toContain("disabled.example.com");
      expect(mcpHosts).not.toContain("api.anthropic.com");

      // Even if someone passes an LLM host directly to additionalAllowedHosts, it stays blocked
      const isAllowed = buildAllowedHostMatcher({
        region: "us-east-1",
        additionalAllowedHosts: [...mcpHosts, "api.openai.com", "api.anthropic.com"],
      });
      expect(isAllowed("mcp.linear.app")).toBe(true);
      expect(isAllowed("mcp.slack.com")).toBe(true);
      expect(isAllowed("api.openai.com")).toBe(false);
      expect(isAllowed("api.anthropic.com")).toBe(false);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("registers the built-in /mcp extension command in Bedrock sessions", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pib-agent-dir-"));
    try {
      const { session, extensionsResult } = await createBedrockAgentSession({
        agentDir: tmpDir,
        cwd: tmpDir,
      });
      try {
        const commandNames = extensionsResult.extensions.flatMap((ext) =>
          [...ext.commands.keys()]
        );
        expect(commandNames).toContain("mcp");
      } finally {
        session.dispose();
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe("bedrock-bridge", () => {
  it("groups consecutive toolResult messages into a single user message", () => {
    const bedrockMessages = convertMessagesToBedrock([
      { role: "user", content: "read two files", timestamp: 1 },
      {
        role: "assistant",
        content: [
          { type: "toolCall", id: "call_1", name: "read", arguments: { path: "a.ts" } },
          { type: "toolCall", id: "call_2", name: "read", arguments: { path: "b.ts" } },
        ],
        api: BEDROCK_CUSTOM_API,
        provider: BEDROCK_PROVIDER_ID,
        model: "us.anthropic.claude-sonnet-5-5",
        usage: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "toolUse",
        timestamp: 2,
      },
      {
        role: "toolResult",
        toolCallId: "call_1",
        toolName: "read",
        content: [{ type: "text", text: "contents of a" }],
        isError: false,
        timestamp: 3,
      },
      {
        role: "toolResult",
        toolCallId: "call_2",
        toolName: "read",
        content: [{ type: "text", text: "contents of b" }],
        isError: false,
        timestamp: 4,
      },
    ]);

    expect(bedrockMessages).toHaveLength(3);
    expect(bedrockMessages[2]?.role).toBe("user");
    expect(bedrockMessages[2]?.content).toHaveLength(2);
  });

  it("streams text and tool calls from Bedrock Converse events into Pi events", async () => {
    const model = getApprovedModels("us-east-1")[0]!;
    const context = normalizeContext({
      systemPrompt: "You are a helpful assistant.",
      messages: [{ role: "user", content: "Hello", timestamp: Date.now() }],
      tools: [
        {
          name: "read",
          description: "Read a file",
          parameters: {
            type: "object",
            properties: { path: { type: "string" } },
            required: ["path"],
          },
        },
      ],
    });

    const commandInput = buildConverseCommandInput({ model, context });
    expect(commandInput.modelId).toBe("us.anthropic.claude-sonnet-5-5");
    expect(commandInput.system?.[0]?.text).toBe("You are a helpful assistant.");
    expect(commandInput.toolConfig?.tools).toHaveLength(1);

    const mockClient: BedrockClientLike = {
      async send() {
        async function* fakeStream(): AsyncGenerator<ConverseStreamOutput> {
          yield { contentBlockDelta: { contentBlockIndex: 0, delta: { text: "Checking " } } };
          yield { contentBlockDelta: { contentBlockIndex: 0, delta: { text: "file." } } };
          yield { contentBlockStop: { contentBlockIndex: 0 } };
          yield {
            contentBlockStart: {
              contentBlockIndex: 1,
              start: { toolUse: { toolUseId: "tu_1", name: "read" } },
            },
          };
          yield {
            contentBlockDelta: {
              contentBlockIndex: 1,
              delta: { toolUse: { input: '{"path":"package.json"}' } },
            },
          };
          yield { contentBlockStop: { contentBlockIndex: 1 } };
          yield { messageStop: { stopReason: "tool_use" as const } };
          yield {
            metadata: {
              usage: { inputTokens: 100, outputTokens: 25, totalTokens: 125 },
              metrics: { latencyMs: 10 },
            },
          };
        }
        return {
          $metadata: { httpStatusCode: 200, requestId: "req-123" },
          stream: fakeStream(),
        };
      },
    };

    const streamSimple = createBedrockStreamSimple({
      region: "us-east-1",
      createClient: () => mockClient,
    });

    const stream = streamSimple(model, context);
    const events: string[] = [];
    for await (const evt of stream) {
      events.push(evt.type);
    }
    const finalMsg = await stream.result();

    expect(events).toEqual([
      "start",
      "text_start",
      "text_delta",
      "text_delta",
      "text_end",
      "toolcall_start",
      "toolcall_delta",
      "toolcall_end",
      "done",
    ]);
    expect(finalMsg.stopReason).toBe("toolUse");
    expect(finalMsg.usage.input).toBe(100);
    expect(finalMsg.usage.output).toBe(25);
    expect(finalMsg.content).toEqual([
      { type: "text", text: "Checking file." },
      {
        type: "toolCall",
        id: "tu_1",
        name: "read",
        arguments: { path: "package.json" },
      },
    ]);
  });
});
