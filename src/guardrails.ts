import type { Api, Model } from "@earendil-works/pi-ai";
import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { BEDROCK_PROVIDER_ID, isApprovedModelId } from "./models.js";

/**
 * Third-party LLM provider env vars that could cause Pi's built-in providers
 * to report themselves as configured and route traffic outside our AWS BAA.
 */
export const BLOCKED_PROVIDER_ENV_VARS = [
  "ANTHROPIC_API_KEY",
  "ANTHROPIC_OAUTH_TOKEN",
  "OPENAI_API_KEY",
  "AZURE_OPENAI_API_KEY",
  "GEMINI_API_KEY",
  "GOOGLE_API_KEY",
  "GOOGLE_APPLICATION_CREDENTIALS",
  "OPENROUTER_API_KEY",
  "XAI_API_KEY",
  "GROQ_API_KEY",
  "CEREBRAS_API_KEY",
  "MISTRAL_API_KEY",
  "DEEPSEEK_API_KEY",
  "TOGETHER_API_KEY",
  "FIREWORKS_API_KEY",
  "HF_TOKEN",
  "HUGGINGFACE_API_KEY",
  "VERCEL_AI_GATEWAY_API_KEY",
  "GITHUB_TOKEN",
  "GH_TOKEN",
  "COPILOT_GITHUB_TOKEN",
  "MINIMAX_API_KEY",
  "MOONSHOT_API_KEY",
  "KIMI_API_KEY",
  "ZAI_API_KEY",
  "NVIDIA_API_KEY",
  "BASETEN_API_KEY",
] as const;

/**
 * Strips non-AWS provider credentials from the process environment and puts Pi
 * into offline catalog mode so no non-BAA providers can authenticate or phone home.
 */
export function stripNonBedrockProviderEnv(
  env: NodeJS.ProcessEnv = process.env
): string[] {
  const removed: string[] = [];
  for (const key of BLOCKED_PROVIDER_ENV_VARS) {
    if (env[key] !== undefined) {
      delete env[key];
      removed.push(key);
    }
  }
  env.PI_OFFLINE = "1";
  return removed;
}

/**
 * Fail-closed check executed right before any Bedrock API call.
 */
export function assertBedrockOnlyModel(model: Model<Api>): void {
  if (model.provider !== BEDROCK_PROVIDER_ID) {
    throw new Error(
      `Blocked inference request to non-BAA provider "${model.provider}". Only "${BEDROCK_PROVIDER_ID}" is permitted.`
    );
  }
  if (!isApprovedModelId(model.id)) {
    throw new Error(
      `Blocked inference request to unapproved Bedrock model "${model.id}".`
    );
  }
}

/**
 * Layer 1 hard-lock on Pi's ModelRuntime:
 * - Hides all built-in non-Bedrock providers from /model, /login, getProviders, getModels, getAvailable.
 * - Freezes provider/credential mutation methods (login, setRuntimeApiKey, registerProvider, etc.).
 * - Enforces assertBedrockOnlyModel() on every stream/complete dispatch and disables image/classifier APIs.
 */
export function lockModelRuntimeToBedrock(runtime: ModelRuntime): ModelRuntime {
  const origGetProviders = runtime.getProviders.bind(runtime);
  const origGetProvider = runtime.getProvider.bind(runtime);
  const origGetModels = runtime.getModels.bind(runtime);
  const origGetModel = runtime.getModel.bind(runtime);
  const origGetModelsOfType = runtime.getModelsOfType.bind(runtime);
  const origGetModelOfType = runtime.getModelOfType.bind(runtime);
  const origGetAllModels = runtime.getAllModels.bind(runtime);
  const origGetAvailable = runtime.getAvailable.bind(runtime);
  const origGetAvailableSnapshot = runtime.getAvailableSnapshot.bind(runtime);
  const origGetAvailableOfType = runtime.getAvailableOfType.bind(runtime);
  const origGetAllAvailable = runtime.getAllAvailable.bind(runtime);
  const origCheckAuth = runtime.checkAuth.bind(runtime);
  const origGetAuth = runtime.getAuth.bind(runtime);
  const origStream = runtime.stream.bind(runtime);
  const origComplete = runtime.complete.bind(runtime);
  const origStreamSimple = runtime.streamSimple.bind(runtime);
  const origCompleteSimple = runtime.completeSimple.bind(runtime);

  const isBedrockProvider = (providerId: string | undefined): boolean =>
    providerId === BEDROCK_PROVIDER_ID;

  // --- Read / catalog methods: expose ONLY metriport-bedrock ---
  runtime.getProviders = () =>
    origGetProviders().filter((p) => p.id === BEDROCK_PROVIDER_ID);

  runtime.getProvider = (providerId) =>
    isBedrockProvider(providerId) ? origGetProvider(providerId) : undefined;

  runtime.getModels = (providerId) => {
    if (providerId !== undefined && !isBedrockProvider(providerId)) return [];
    return origGetModels(BEDROCK_PROVIDER_ID).filter((m) => isApprovedModelId(m.id));
  };

  runtime.getModel = (providerId, modelId) => {
    if (!isBedrockProvider(providerId) || !isApprovedModelId(modelId)) return undefined;
    return origGetModel(providerId, modelId);
  };

  runtime.getModelsOfType = (type, providerId) => {
    if (providerId !== undefined && !isBedrockProvider(providerId)) return [];
    return origGetModelsOfType(type, BEDROCK_PROVIDER_ID);
  };

  runtime.getModelOfType = (type, providerId, modelId) => {
    if (!isBedrockProvider(providerId) || !isApprovedModelId(modelId)) return undefined;
    return origGetModelOfType(type, providerId, modelId);
  };

  runtime.getAllModels = (providerId) => {
    if (providerId !== undefined && !isBedrockProvider(providerId)) return [];
    return origGetAllModels(BEDROCK_PROVIDER_ID);
  };

  runtime.getAvailable = async (providerId, options) => {
    if (providerId !== undefined && !isBedrockProvider(providerId)) return [];
    const available = await origGetAvailable(BEDROCK_PROVIDER_ID, options);
    return available.filter(
      (m) => m.provider === BEDROCK_PROVIDER_ID && isApprovedModelId(m.id)
    );
  };

  runtime.getAvailableSnapshot = () =>
    origGetAvailableSnapshot().filter(
      (m) => m.provider === BEDROCK_PROVIDER_ID && isApprovedModelId(m.id)
    );

  runtime.getAvailableOfType = async (type, providerId, options) => {
    if (providerId !== undefined && !isBedrockProvider(providerId)) return [];
    return origGetAvailableOfType(type, BEDROCK_PROVIDER_ID, options);
  };

  runtime.getAllAvailable = async (providerId, options) => {
    if (providerId !== undefined && !isBedrockProvider(providerId)) return [];
    return origGetAllAvailable(BEDROCK_PROVIDER_ID, options);
  };

  runtime.checkAuth = async (providerId, options) => {
    if (!isBedrockProvider(providerId)) return undefined;
    return origCheckAuth(providerId, options);
  };

  runtime.getAuth = (async (
    target: string | { provider: string },
    overrides?: Parameters<ModelRuntime["getAuth"]>[1]
  ) => {
    const providerId = typeof target === "string" ? target : target.provider;
    if (!isBedrockProvider(providerId)) return undefined;
    return origGetAuth(target as never, overrides);
  }) as ModelRuntime["getAuth"];

  // --- Dispatch methods: fail closed for anything outside metriport-bedrock ---
  runtime.stream = (model, context, options) => {
    assertBedrockOnlyModel(model);
    return origStream(model, context, options);
  };

  runtime.complete = (model, context, options) => {
    assertBedrockOnlyModel(model);
    return origComplete(model, context, options);
  };

  runtime.streamSimple = (model, context, options) => {
    assertBedrockOnlyModel(model);
    return origStreamSimple(model, context, options);
  };

  runtime.completeSimple = (model, context, options) => {
    assertBedrockOnlyModel(model);
    return origCompleteSimple(model, context, options);
  };

  runtime.streamDeferred = () => {
    throw new Error(
      "Deferred streaming is disabled; only direct AWS Bedrock Converse is permitted."
    );
  };

  runtime.generateImages = async () => {
    throw new Error(
      "External image generation is disabled; only AWS Bedrock Converse is permitted."
    );
  };

  runtime.classify = async () => {
    throw new Error(
      "External classifier calls are disabled; only AWS Bedrock Converse is permitted."
    );
  };

  // --- Mutation / auth methods: permanently disabled ---
  runtime.login = async (providerId) => {
    throw new Error(
      `Login for "${providerId}" is disabled. Only AWS Bedrock via AWS_PROFILE is permitted.`
    );
  };

  runtime.logout = async () => {
    throw new Error("Provider logout is disabled in Bedrock-only mode.");
  };

  runtime.setRuntimeApiKey = async (providerId) => {
    throw new Error(
      `Setting runtime API key for "${providerId}" is disabled. Only AWS Bedrock via AWS_PROFILE is permitted.`
    );
  };

  runtime.registerProvider = (providerId) => {
    throw new Error(
      `Registering provider "${providerId}" is disabled. ModelRuntime is locked to AWS Bedrock.`
    );
  };

  runtime.registerNativeProvider = (provider) => {
    throw new Error(
      `Registering provider "${provider.id}" is disabled. ModelRuntime is locked to AWS Bedrock.`
    );
  };

  runtime.registerVirtualModel = (definition) => {
    throw new Error(
      `Registering virtual model "${definition.id}" is disabled. ModelRuntime is locked to AWS Bedrock.`
    );
  };

  runtime.unregisterProvider = (providerId) => {
    throw new Error(
      `Unregistering provider "${providerId}" is disabled. ModelRuntime is locked to AWS Bedrock.`
    );
  };

  return runtime;
}
