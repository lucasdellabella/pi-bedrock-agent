import type { Model } from "@earendil-works/pi-ai";

export const BEDROCK_PROVIDER_ID = "metriport-bedrock" as const;
export const BEDROCK_CUSTOM_API = "metriport-bedrock-converse" as const;

export type ApprovedBedrockModelId =
  | "us.anthropic.claude-sonnet-5-5"
  | "us.anthropic.claude-opus-5-5";

export const DEFAULT_BEDROCK_REGION = "us-east-1";
export const DEFAULT_BEDROCK_MODEL_ID: ApprovedBedrockModelId = "us.anthropic.claude-sonnet-5-5";

const MODEL_ALIASES: Record<string, ApprovedBedrockModelId> = {
  sonnet: "us.anthropic.claude-sonnet-5-5",
  "claude-sonnet-5-5": "us.anthropic.claude-sonnet-5-5",
  "anthropic.claude-sonnet-5-5": "us.anthropic.claude-sonnet-5-5",
  "us.anthropic.claude-sonnet-5-5": "us.anthropic.claude-sonnet-5-5",
  opus: "us.anthropic.claude-opus-5-5",
  "claude-opus-5-5": "us.anthropic.claude-opus-5-5",
  "anthropic.claude-opus-5-5": "us.anthropic.claude-opus-5-5",
  "us.anthropic.claude-opus-5-5": "us.anthropic.claude-opus-5-5",
};

export function buildBedrockRuntimeBaseUrl(region: string): string {
  return `https://bedrock-runtime.${region}.amazonaws.com`;
}

export function getApprovedModels(region: string): readonly Model<typeof BEDROCK_CUSTOM_API>[] {
  const baseUrl = buildBedrockRuntimeBaseUrl(region);

  return [
    {
      id: "us.anthropic.claude-sonnet-5-5",
      name: "Claude Sonnet 5.5 (Bedrock US)",
      api: BEDROCK_CUSTOM_API,
      provider: BEDROCK_PROVIDER_ID,
      baseUrl,
      reasoning: true,
      input: ["text", "image"],
      cost: {
        input: 3,
        output: 15,
        cacheRead: 0.3,
        cacheWrite: 3.75,
      },
      contextWindow: 200_000,
      maxTokens: 16_384,
      label: "US BAA",
    },
    {
      id: "us.anthropic.claude-opus-5-5",
      name: "Claude Opus 5.5 (Bedrock US)",
      api: BEDROCK_CUSTOM_API,
      provider: BEDROCK_PROVIDER_ID,
      baseUrl,
      reasoning: true,
      input: ["text", "image"],
      cost: {
        input: 15,
        output: 75,
        cacheRead: 1.5,
        cacheWrite: 18.75,
      },
      contextWindow: 200_000,
      maxTokens: 16_384,
      label: "US BAA",
    },
  ];
}

export function isApprovedModelId(id: string): id is ApprovedBedrockModelId {
  return (
    id === "us.anthropic.claude-sonnet-5-5" || id === "us.anthropic.claude-opus-5-5"
  );
}

export function resolveApprovedModelId(input: string): ApprovedBedrockModelId {
  const normalized = input.trim();
  const resolved = MODEL_ALIASES[normalized];
  if (!resolved) {
    const allowed = Object.keys(MODEL_ALIASES).join(", ");
    throw new Error(
      `Model "${input}" is not in the approved AWS Bedrock allowlist. Allowed values: ${allowed}`
    );
  }
  return resolved;
}
