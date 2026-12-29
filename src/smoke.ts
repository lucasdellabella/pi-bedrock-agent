import "dotenv/config";
import path from "node:path";
import { BEDROCK_PROVIDER_ID, type ApprovedBedrockModelId } from "./models.js";
import { createBedrockAgentSession } from "./session.js";

const MODELS_TO_TEST: readonly ApprovedBedrockModelId[] = [
  "us.anthropic.claude-sonnet-5-5",
  "us.anthropic.claude-opus-5-5",
];

async function runModelSmokeTest(modelId: ApprovedBedrockModelId): Promise<void> {
  console.log(`\n=== Testing ${modelId} ===`);
  const startMs = Date.now();

  const { session, modelRuntime, selectedModel, region, profile } =
    await createBedrockAgentSession({
      model: modelId,
      cwd: path.resolve(process.cwd()),
      tools: ["read", "ls"],
    });

  // Verify non-Bedrock providers are NOT available (defense-in-depth check).
  const available = await modelRuntime.getAvailable();
  const nonBedrock = available.filter((m) => m.provider !== BEDROCK_PROVIDER_ID);
  if (nonBedrock.length > 0) {
    throw new Error(
      `Guardrail check failed: found non-Bedrock available providers: ${[
        ...new Set(nonBedrock.map((m) => m.provider)),
      ].join(", ")}`
    );
  }
  console.log(
    `Guardrail OK: only "${BEDROCK_PROVIDER_ID}" is available (${available.length} approved models), region=${region}, profile=${profile ?? "default"}`
  );

  const toolCallsSeen: string[] = [];
  let streamedChars = 0;

  const unsubscribe = session.subscribe((event) => {
    if (event.type === "message_update" && event.assistantMessageEvent.type === "text_delta") {
      streamedChars += event.assistantMessageEvent.delta.length;
    } else if (event.type === "tool_execution_start") {
      toolCallsSeen.push(event.toolName);
      console.log(`  [tool_start] ${event.toolName}(${JSON.stringify(event.args)})`);
    } else if (event.type === "tool_execution_end") {
      console.log(`  [tool_end]   ${event.toolName} isError=${event.isError}`);
    }
  });

  try {
    await session.prompt(
      'Use the read tool to inspect package.json in the current directory, then reply in one short sentence with the package "name" and "version".'
    );

    const answer = session.getLastAssistantText()?.trim() ?? "";
    const elapsedMs = Date.now() - startMs;

    const assistantMessages = session.messages.filter((m) => m.role === "assistant");
    const lastAssistant = assistantMessages[assistantMessages.length - 1];
    const totalInput = assistantMessages.reduce((sum, m) => sum + m.usage.input, 0);
    const totalOutput = assistantMessages.reduce((sum, m) => sum + m.usage.output, 0);
    const totalCost = assistantMessages.reduce((sum, m) => sum + m.usage.cost.total, 0);

    console.log(`  Model:    ${selectedModel.id}`);
    console.log(`  Tools:    ${toolCallsSeen.join(", ") || "(none)"}`);
    console.log(`  Streamed: ${streamedChars} chars`);
    console.log(`  Tokens:   in=${totalInput}, out=${totalOutput}, estCost=$${totalCost.toFixed(5)}`);
    console.log(`  Stop:     ${lastAssistant?.stopReason ?? "unknown"} (${elapsedMs}ms)`);
    if (lastAssistant?.errorMessage) {
      console.log(`  Error:    ${lastAssistant.errorMessage}`);
    }
    console.log(`  Response: ${answer}`);

    if (!toolCallsSeen.includes("read")) {
      throw new Error(`Expected model ${modelId} to invoke the "read" tool, saw: ${toolCallsSeen.join(", ")}`);
    }
    if (!answer.includes("pi-bedrock-agent")) {
      throw new Error(`Expected response to include package name "pi-bedrock-agent", got: ${answer}`);
    }
  } finally {
    unsubscribe();
    session.dispose();
  }
}

async function main(): Promise<void> {
  const failures: Array<{ modelId: string; error: string }> = [];
  for (const modelId of MODELS_TO_TEST) {
    try {
      await runModelSmokeTest(modelId);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      failures.push({ modelId, error: msg });
      console.error(`  [FAIL] ${modelId}: ${msg}`);
    }
  }

  if (failures.length > 0) {
    console.error(`\n${failures.length}/${MODELS_TO_TEST.length} model smoke tests failed.`);
    process.exitCode = 1;
    return;
  }
  console.log("\nAll Bedrock smoke tests passed!");
}

await main();
