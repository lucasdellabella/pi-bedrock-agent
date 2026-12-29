#!/usr/bin/env node
import "dotenv/config";
import { Command } from "commander";
import { initTheme, InteractiveMode, runPrintMode } from "@earendil-works/pi-coding-agent";
import {
  DEFAULT_BEDROCK_MODEL_ID,
  DEFAULT_BEDROCK_REGION,
  getApprovedModels,
} from "./models.js";
import {
  createBedrockAgentRuntime,
  DEFAULT_CODING_TOOLS,
  DEFAULT_READONLY_TOOLS,
} from "./session.js";

const program = new Command();

program
  .name("pib")
  .description(
    "BAA-compliant interactive & single-shot Pi agent CLI routed exclusively through AWS Bedrock using AWS_PROFILE."
  )
  .argument("[prompt]", "Optional initial prompt (opens interactive TUI unless -p is passed)")
  .option(
    "-m, --model <model>",
    'Model alias ("sonnet" | "opus") or Bedrock ID',
    process.env.BEDROCK_MODEL ?? DEFAULT_BEDROCK_MODEL_ID
  )
  .option("-p, --prompt <text>", "Run a single-shot prompt and exit (non-interactive)")
  .option("--profile <name>", "AWS_PROFILE name", process.env.AWS_PROFILE)
  .option(
    "--region <region>",
    "AWS region for Bedrock Runtime",
    process.env.AWS_REGION ?? DEFAULT_BEDROCK_REGION
  )
  .option("--cwd <dir>", "Working directory for tools", process.cwd())
  .option("--read-only", "Restrict built-in tools to read-only (read, grep, find, ls, tool_search)", false)
  .option(
    "--allow-mcp-writes",
    "Allow mutating MCP tools (create/update/delete/post/send). Blocked by default.",
    false
  )
  .option("--no-session", "Keep session strictly in memory (do not persist under ~/.pi/agent/sessions)")
  .option("--tools <list>", "Explicit comma-separated allowlist of Pi tools")
  .option("--json", "Output raw JSON event stream in --prompt mode", false)
  .option("--list-models", "List approved Bedrock models and exit", false)
  .action(async (positionalPrompt: string | undefined, opts) => {
    if (opts.listModels) {
      const models = getApprovedModels(opts.region);
      for (const m of models) {
        console.log(`${m.id}\t${m.name} (ctx=${m.contextWindow}, maxOut=${m.maxTokens})`);
      }
      return;
    }

    const tools = opts.tools
      ? String(opts.tools)
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      : opts.readOnly
        ? DEFAULT_READONLY_TOOLS
        : DEFAULT_CODING_TOOLS;

    const { runtime } = await createBedrockAgentRuntime({
      model: opts.model,
      profile: opts.profile,
      region: opts.region,
      cwd: opts.cwd,
      tools,
      allowMcpWrites: Boolean(opts.allowMcpWrites),
      noSession: opts.session === false,
    });

    if (opts.prompt) {
      try {
        const exitCode = await runPrintMode(runtime, {
          mode: opts.json ? "json" : "text",
          initialMessage: opts.prompt,
        });
        if (exitCode !== 0) {
          process.exitCode = exitCode;
        }
      } finally {
        await runtime.dispose();
      }
      return;
    }

    initTheme(runtime.services.settingsManager.getTheme(), true);
    const interactive = new InteractiveMode(runtime, {
      ...(positionalPrompt ? { initialMessage: positionalPrompt } : {}),
    });
    try {
      await interactive.run();
    } finally {
      await runtime.dispose();
    }
  });

await program.parseAsync(process.argv);
