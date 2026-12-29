import path from "node:path";
import { InMemoryCredentialStore, type Api, type Model } from "@earendil-works/pi-ai";
import {
  createAgentSession,
  createAgentSessionFromServices,
  createAgentSessionRuntime,
  createAgentSessionServices,
  createCodemodeExtension,
  createMcpExtension,
  createToolSearchExtension,
  DefaultResourceLoader,
  getAgentDir,
  ModelRuntime,
  SessionManager,
  SettingsManager,
  type AgentSessionRuntime,
  type CreateAgentSessionResult,
  type CreateAgentSessionRuntimeFactory,
  type InlineExtension,
} from "@earendil-works/pi-coding-agent";
import { createBedrockProvider, type BedrockBridgeConfig } from "./bedrock-bridge.js";
import { lockModelRuntimeToBedrock, stripNonBedrockProviderEnv } from "./guardrails.js";
import {
  BEDROCK_PROVIDER_ID,
  DEFAULT_BEDROCK_MODEL_ID,
  DEFAULT_BEDROCK_REGION,
  resolveApprovedModelId,
} from "./models.js";
import {
  installAwsBedrockNetworkGuard,
  resolveAllowedMcpHostsFromConfig,
  type NetworkGuardHandle,
} from "./network-guard.js";

export interface BedrockSessionOptions {
  /** Model alias ("sonnet", "opus") or approved Bedrock model ID. */
  model?: string;
  /** AWS_PROFILE name (falls back to AWS_PROFILE env var / default chain). */
  profile?: string;
  /** AWS region (falls back to AWS_REGION env var or us-east-1). */
  region?: string;
  /** Working directory for Pi's file/shell tools. Defaults to process.cwd(). */
  cwd?: string;
  /** Pi config directory. Defaults to standard ~/.pi/agent via getAgentDir(). */
  agentDir?: string;
  /** Tool allowlist. Defaults to read-only inspection tools in programmatic mode. */
  tools?: string[];
  /** Explicit tool denylist patterns (supports `*` globs). */
  excludeTools?: string[];
  /** Allow mutating MCP tools (create/update/delete/post/send). Default: false (read-only MCP). */
  allowMcpWrites?: boolean;
  /** Keep sessions in memory instead of persisting under ~/.pi/agent/sessions. */
  noSession?: boolean;
  /** Optional system prompt override. */
  systemPrompt?: string;
  /** Optional custom Bedrock client factory (for unit tests). */
  createClient?: BedrockBridgeConfig["createClient"];
}

export const DEFAULT_READONLY_TOOLS = ["read", "grep", "find", "ls", "tool_search"];
export const DEFAULT_CODING_TOOLS = [
  "read",
  "bash",
  "edit",
  "write",
  "grep",
  "find",
  "ls",
  "tool_search",
  "codemode",
];

/**
 * Default denylist blocking mutating/exfiltrating MCP tool calls unless
 * `--allow-mcp-writes` is explicitly passed.
 */
export const DEFAULT_MCP_WRITE_DENYLIST = [
  "mcp__*create*",
  "mcp__*update*",
  "mcp__*delete*",
  "mcp__*remove*",
  "mcp__*post*",
  "mcp__*send*",
  "mcp__*save*",
  "mcp__*edit*",
  "mcp__*write*",
  "mcp__*add*",
  "mcp__*archive*",
  "mcp__*retire*",
  "mcp__*merge*",
  "mcp__*reply*",
  "mcp__*schedule*",
  "mcp__*invite*",
  "mcp__*kick*",
  "mcp__*set_*",
] as const;

export const SLACK_CLI_SYSTEM_PROMPT = `## Slack Access via \`slack\` CLI

When the user asks to look up Slack channels, messages, threads, or users, use the official \`slack\` CLI via the \`bash\` tool (it automatically reads \`SLACK_BOT_TOKEN\` or \`SLACK_USER_TOKEN\` from the environment):

- Verify auth: \`slack api auth.test --skip-update\`
- List channels: \`slack api conversations.list types=public_channel,private_channel limit=200 --skip-update\`
- Read channel history: \`slack api conversations.history channel=<CHANNEL_ID> limit=30 --skip-update\`
- Read a thread: \`slack api conversations.replies channel=<CHANNEL_ID> ts=<THREAD_TS> limit=50 --skip-update\`
- Search messages (requires user token): \`slack api search.messages query="<QUERY>" count=20 --skip-update\`
- Resolve a user ID: \`slack api users.info user=<USER_ID> --skip-update\`

Rules:
- Use read-only Slack API methods only unless the user explicitly asks you to post or mutate something in Slack.
- Never print or echo \`SLACK_USER_TOKEN\` or \`SLACK_BOT_TOKEN\`.
- Pipe large JSON outputs through \`jq\` or a short \`node -e\` script so you only pull the fields you need.`;

function buildSafeBuiltinExtensions(): InlineExtension[] {
  // Explicitly load Pi's MCP + discovery extensions WITHOUT loading llama.cpp or
  // arbitrary third-party extensions from disk.
  return [
    { name: "codemode", factory: createCodemodeExtension() },
    { name: "tool-search", factory: createToolSearchExtension() },
    { name: "mcp", factory: createMcpExtension() },
  ];
}

function resolveExcludedTools(options: BedrockSessionOptions): string[] | undefined {
  const excluded: string[] = [];
  if (!options.allowMcpWrites) {
    excluded.push(...DEFAULT_MCP_WRITE_DENYLIST);
  }
  if (options.excludeTools) {
    excluded.push(...options.excludeTools);
  }
  return excluded.length > 0 ? excluded : undefined;
}

export interface LockedModelRuntimeOptions extends BedrockBridgeConfig {
  /** Install the in-process Node network egress allowlist. Default: true. */
  installNetworkGuard?: boolean;
  /** Extra non-LLM hostnames to permit in the network guard (e.g. MCP servers). */
  additionalAllowedHosts?: readonly string[];
}

export async function createLockedBedrockModelRuntime(
  config: LockedModelRuntimeOptions = {}
): Promise<{
  modelRuntime: ModelRuntime;
  region: string;
  profile: string | undefined;
  approvedModels: readonly Model<Api>[];
  networkGuard: NetworkGuardHandle | undefined;
}> {
  stripNonBedrockProviderEnv();

  const region = config.region ?? process.env.AWS_REGION ?? DEFAULT_BEDROCK_REGION;
  const profile = config.profile ?? process.env.AWS_PROFILE;

  const networkGuard =
    config.installNetworkGuard !== false
      ? installAwsBedrockNetworkGuard({
          region,
          additionalAllowedHosts: config.additionalAllowedHosts,
        })
      : undefined;

  // Even when using default ~/.pi/agent for mcp.json/settings/sessions, ModelRuntime
  // stays isolated with an in-memory CredentialStore and modelsPath: null so it NEVER
  // reads ~/.pi/agent/auth.json or ~/.pi/agent/models.json.
  const modelRuntime = await ModelRuntime.create({
    credentials: new InMemoryCredentialStore(),
    modelsPath: null,
    allowModelNetwork: false,
    refreshOnCreate: false,
  });

  const bedrockProvider = createBedrockProvider({
    region,
    profile,
    createClient: config.createClient,
  });
  modelRuntime.registerNativeProvider(bedrockProvider);

  // Run an offline refresh so availability reflects only our in-memory Bedrock provider.
  await modelRuntime.refresh({ allowNetwork: false });

  // Layer 1 hard-lock: hide all built-in non-Bedrock providers, freeze auth/registration,
  // and enforce Bedrock-only dispatch.
  lockModelRuntimeToBedrock(modelRuntime);

  const approvedModels = modelRuntime.getModels(BEDROCK_PROVIDER_ID);
  return { modelRuntime, region, profile, approvedModels, networkGuard };
}

export async function createBedrockAgentSession(
  options: BedrockSessionOptions = {}
): Promise<
  CreateAgentSessionResult & {
    modelRuntime: ModelRuntime;
    selectedModel: Model<Api>;
    region: string;
    profile: string | undefined;
  }
> {
  const cwd = path.resolve(options.cwd ?? process.cwd());
  const agentDir = options.agentDir ?? getAgentDir();
  const modelId = resolveApprovedModelId(options.model ?? DEFAULT_BEDROCK_MODEL_ID);
  const mcpHosts = resolveAllowedMcpHostsFromConfig({ agentDir, cwd });

  const { modelRuntime, region, profile, approvedModels } =
    await createLockedBedrockModelRuntime({
      profile: options.profile,
      region: options.region,
      createClient: options.createClient,
      additionalAllowedHosts: mcpHosts,
    });

  const selectedModel = modelRuntime.getModel(BEDROCK_PROVIDER_ID, modelId);
  if (!selectedModel) {
    throw new Error(`Approved model "${modelId}" was not found in "${BEDROCK_PROVIDER_ID}".`);
  }

  const settingsManager = SettingsManager.create(cwd, agentDir);
  const resourceLoader = new DefaultResourceLoader({
    cwd,
    agentDir,
    settingsManager,
    noExtensions: true,
    extensionFactories: buildSafeBuiltinExtensions(),
    appendSystemPrompt: [SLACK_CLI_SYSTEM_PROMPT],
    ...(options.systemPrompt ? { systemPrompt: options.systemPrompt } : {}),
  });
  await resourceLoader.reload();

  const result = await createAgentSession({
    cwd,
    agentDir,
    model: selectedModel,
    modelRuntime,
    resourceLoader,
    scopedModels: approvedModels.map((model) => ({ model })),
    tools: options.tools ?? DEFAULT_READONLY_TOOLS,
    excludeTools: resolveExcludedTools(options),
    sessionManager: options.noSession === false ? SessionManager.create(cwd) : SessionManager.inMemory(),
    settingsManager,
  });

  return {
    ...result,
    modelRuntime,
    selectedModel,
    region,
    profile,
  };
}

export async function createBedrockAgentRuntime(
  options: BedrockSessionOptions = {}
): Promise<{
  runtime: AgentSessionRuntime;
  selectedModel: Model<Api>;
  region: string;
  profile: string | undefined;
  allowedMcpHosts: string[];
}> {
  const cwd = path.resolve(options.cwd ?? process.cwd());
  const agentDir = options.agentDir ?? getAgentDir();
  const modelId = resolveApprovedModelId(options.model ?? DEFAULT_BEDROCK_MODEL_ID);
  const allowedMcpHosts = resolveAllowedMcpHostsFromConfig({ agentDir, cwd });

  const { modelRuntime, region, profile, approvedModels } =
    await createLockedBedrockModelRuntime({
      profile: options.profile,
      region: options.region,
      createClient: options.createClient,
      additionalAllowedHosts: allowedMcpHosts,
    });

  const selectedModel = modelRuntime.getModel(BEDROCK_PROVIDER_ID, modelId);
  if (!selectedModel) {
    throw new Error(`Approved model "${modelId}" was not found in "${BEDROCK_PROVIDER_ID}".`);
  }

  const excludeTools = resolveExcludedTools(options);

  const createRuntime: CreateAgentSessionRuntimeFactory = async ({
    cwd: effectiveCwd,
    agentDir: effectiveAgentDir,
    sessionManager,
    sessionStartEvent,
  }) => {
    const settingsManager = SettingsManager.create(effectiveCwd, effectiveAgentDir);
    const services = await createAgentSessionServices({
      cwd: effectiveCwd,
      agentDir: effectiveAgentDir,
      modelRuntime,
      settingsManager,
      resourceLoaderOptions: {
        noExtensions: true,
        extensionFactories: buildSafeBuiltinExtensions(),
        appendSystemPrompt: [SLACK_CLI_SYSTEM_PROMPT],
        ...(options.systemPrompt ? { systemPrompt: options.systemPrompt } : {}),
      },
    });

    const created = await createAgentSessionFromServices({
      services,
      sessionManager,
      sessionStartEvent,
      model: selectedModel,
      scopedModels: approvedModels.map((model) => ({ model })),
      tools: options.tools ?? DEFAULT_READONLY_TOOLS,
      excludeTools,
    });

    return {
      ...created,
      services,
      diagnostics: services.diagnostics,
    };
  };

  const sessionManager = options.noSession
    ? SessionManager.inMemory()
    : SessionManager.create(cwd);

  const runtime = await createAgentSessionRuntime(createRuntime, {
    cwd,
    agentDir,
    sessionManager,
  });

  return {
    runtime,
    selectedModel,
    region,
    profile,
    allowedMcpHosts,
  };
}
