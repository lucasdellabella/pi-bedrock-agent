import {
  BedrockRuntimeClient,
  ConversationRole,
  ConverseStreamCommand,
  ImageFormat,
  StopReason as BedrockStopReason,
  ToolResultStatus,
  type ContentBlock,
  type ConverseStreamCommandInput,
  type ConverseStreamOutput,
  type Message as BedrockMessage,
  type SystemContentBlock,
  type Tool as BedrockTool,
  type ToolChoice as BedrockToolChoice,
  type ToolConfiguration,
  type ToolResultContentBlock,
} from "@aws-sdk/client-bedrock-runtime";
import { fromNodeProviderChain } from "@aws-sdk/credential-providers";
import type { DocumentType } from "@smithy/types";
import {
  calculateCost,
  collapseSystemMessages,
  createAssistantMessageEventStream,
  createProvider,
  getCurrentSystemPrompt,
  getCurrentTools,
  parseStreamingJson,
  withoutInitialSystemMessage,
  type Api,
  type AssistantMessage,
  type AssistantMessageEventStream,
  type ImageContent,
  type JsonObject,
  type Message,
  type Model,
  type Provider,
  type SimpleStreamOptions,
  type StopReason,
  type TextContent,
  type ThinkingContent,
  type Tool,
  type ToolCall,
  type ToolResultMessage,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import { assertBedrockOnlyModel } from "./guardrails.js";
import {
  BEDROCK_CUSTOM_API,
  BEDROCK_PROVIDER_ID,
  buildBedrockRuntimeBaseUrl,
  DEFAULT_BEDROCK_REGION,
  getApprovedModels,
} from "./models.js";

export interface BedrockBridgeConfig {
  profile?: string;
  region?: string;
  /** Optional custom client factory (primarily for unit tests). */
  createClient?: (params: { region: string; profile?: string }) => BedrockClientLike;
}

export interface BedrockClientLike {
  send(
    command: ConverseStreamCommand,
    options?: { abortSignal?: AbortSignal }
  ): Promise<{
    $metadata?: { httpStatusCode?: number; requestId?: string };
    stream?: AsyncIterable<ConverseStreamOutput>;
  }>;
}

type StreamBlock = (TextContent | ThinkingContent | ToolCall) & {
  bedrockIndex: number;
  partialJson?: string;
};

const EMPTY_TEXT_PLACEHOLDER = " ";

export function createBedrockRuntimeClient({
  region,
  profile,
}: {
  region: string;
  profile?: string;
}): BedrockRuntimeClient {
  return new BedrockRuntimeClient({
    region,
    credentials: fromNodeProviderChain(profile ? { profile } : {}),
  });
}

export function sanitizeToolUseId(id: string): string {
  const cleaned = id.replace(/[^a-zA-Z0-9_-]/g, "_");
  return cleaned.length > 64 ? cleaned.slice(0, 64) : cleaned || "tool_call";
}

function mapImageFormat(mimeType: string): ImageFormat {
  switch (mimeType.toLowerCase()) {
    case "image/jpeg":
    case "image/jpg":
      return ImageFormat.JPEG;
    case "image/png":
      return ImageFormat.PNG;
    case "image/gif":
      return ImageFormat.GIF;
    case "image/webp":
      return ImageFormat.WEBP;
    default:
      throw new Error(`Unsupported image MIME type for Bedrock Converse: ${mimeType}`);
  }
}

function toBedrockImageBlock(image: ImageContent): ContentBlock {
  return {
    image: {
      format: mapImageFormat(image.mimeType),
      source: {
        bytes: Buffer.from(image.data, "base64"),
      },
    },
  };
}

function convertToolResultContent(
  content: (TextContent | ImageContent)[]
): ToolResultContentBlock[] {
  const blocks: ToolResultContentBlock[] = [];
  for (const item of content) {
    if (item.type === "text") {
      blocks.push({ text: item.text || EMPTY_TEXT_PLACEHOLDER });
    } else if (item.type === "image") {
      blocks.push({
        image: {
          format: mapImageFormat(item.mimeType),
          source: { bytes: Buffer.from(item.data, "base64") },
        },
      });
    }
  }
  return blocks.length > 0 ? blocks : [{ text: EMPTY_TEXT_PLACEHOLDER }];
}

export function convertMessagesToBedrock(messages: readonly Message[]): BedrockMessage[] {
  const result: BedrockMessage[] = [];

  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (!msg || msg.role === "system") continue;

    if (msg.role === "user") {
      const content: ContentBlock[] =
        typeof msg.content === "string"
          ? [{ text: msg.content || EMPTY_TEXT_PLACEHOLDER }]
          : msg.content.map((block) =>
              block.type === "text"
                ? { text: block.text || EMPTY_TEXT_PLACEHOLDER }
                : toBedrockImageBlock(block)
            );
      result.push({
        role: ConversationRole.USER,
        content: content.length > 0 ? content : [{ text: EMPTY_TEXT_PLACEHOLDER }],
      });
      continue;
    }

    if (msg.role === "assistant") {
      const content: ContentBlock[] = [];
      for (const block of msg.content) {
        if (block.type === "text") {
          if (block.text.length > 0) {
            content.push({ text: block.text });
          }
        } else if (block.type === "thinking") {
          if (block.redacted && block.thinkingSignature) {
            content.push({
              reasoningContent: {
                redactedContent: Buffer.from(block.thinkingSignature, "base64"),
              },
            });
          } else if (block.thinking.length > 0) {
            content.push({
              reasoningContent: {
                reasoningText: {
                  text: block.thinking,
                  ...(block.thinkingSignature ? { signature: block.thinkingSignature } : {}),
                },
              },
            });
          }
        } else if (block.type === "toolCall") {
          content.push({
            toolUse: {
              toolUseId: sanitizeToolUseId(block.id),
              name: block.name,
              input: block.arguments as DocumentType,
            },
          });
        }
      }
      if (content.length > 0) {
        result.push({
          role: ConversationRole.ASSISTANT,
          content,
        });
      }
      continue;
    }

    if (msg.role === "toolResult") {
      // Bedrock Converse requires consecutive tool results to be grouped into a single user message.
      const toolBlocks: ContentBlock[] = [];
      let j = i;
      while (j < messages.length && messages[j]?.role === "toolResult") {
        const toolMsg = messages[j] as ToolResultMessage;
        toolBlocks.push({
          toolResult: {
            toolUseId: sanitizeToolUseId(toolMsg.toolCallId),
            content: convertToolResultContent(toolMsg.content),
            status: toolMsg.isError ? ToolResultStatus.ERROR : ToolResultStatus.SUCCESS,
          },
        });
        j++;
      }
      i = j - 1;
      result.push({
        role: ConversationRole.USER,
        content: toolBlocks,
      });
    }
  }

  return result;
}

export function convertToolsToBedrock(
  tools: readonly Tool[],
  toolChoice?: SimpleStreamOptions["toolChoice"]
): ToolConfiguration | undefined {
  if (tools.length === 0 || toolChoice === "none") {
    return undefined;
  }

  const bedrockTools: BedrockTool[] = tools.map((tool) => ({
    toolSpec: {
      name: tool.name,
      description: tool.description || tool.name,
      inputSchema: {
        json: tool.parameters as DocumentType,
      },
    },
  }));

  const bedrockToolChoice: BedrockToolChoice | undefined =
    toolChoice === "auto" ? { auto: {} } : undefined;

  return {
    tools: bedrockTools,
    ...(bedrockToolChoice ? { toolChoice: bedrockToolChoice } : {}),
  };
}

function mapStopReason(reason: string | undefined): Extract<StopReason, "stop" | "length" | "toolUse"> {
  switch (reason) {
    case BedrockStopReason.TOOL_USE:
      return "toolUse";
    case BedrockStopReason.MAX_TOKENS:
      return "length";
    default:
      return "stop";
  }
}

export function buildConverseCommandInput({
  model,
  context,
  options,
}: {
  model: Model<Api>;
  context: TranscriptContext;
  options?: SimpleStreamOptions;
}): ConverseStreamCommandInput {
  const collapsed = collapseSystemMessages(context);
  const systemPrompt = getCurrentSystemPrompt(collapsed.messages);
  const tools = getCurrentTools(collapsed.messages);
  const conversationMessages = withoutInitialSystemMessage(collapsed.messages);

  const system: SystemContentBlock[] | undefined = systemPrompt.trim()
    ? [{ text: systemPrompt }]
    : undefined;

  const toolConfig = convertToolsToBedrock(tools, options?.toolChoice);

  return {
    modelId: model.id,
    messages: convertMessagesToBedrock(conversationMessages),
    ...(system ? { system } : {}),
    inferenceConfig: {
      maxTokens: options?.maxTokens ?? model.maxTokens,
      ...(options?.temperature !== undefined ? { temperature: options.temperature } : {}),
    },
    ...(toolConfig ? { toolConfig } : {}),
  };
}

function toJsonObject(value: unknown): JsonObject {
  if (value !== null && typeof value === "object" && !Array.isArray(value)) {
    return value as JsonObject;
  }
  return {};
}

export function createBedrockStreamSimple(config: BedrockBridgeConfig) {
  const region = config.region ?? process.env.AWS_REGION ?? DEFAULT_BEDROCK_REGION;
  const profile = config.profile ?? process.env.AWS_PROFILE;
  const clientFactory = config.createClient ?? createBedrockRuntimeClient;

  return function streamSimple(
    model: Model<Api>,
    context: TranscriptContext,
    options?: SimpleStreamOptions
  ): AssistantMessageEventStream {
    assertBedrockOnlyModel(model);

    const eventStream = createAssistantMessageEventStream();

    void (async () => {
      const output: AssistantMessage = {
        role: "assistant",
        content: [],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "pending",
        timestamp: Date.now(),
      };

      const blocks: StreamBlock[] = [];
      let started = false;

      const findBlockEntry = (bedrockIndex: number) => {
        const contentIndex = blocks.findIndex((b) => b.bedrockIndex === bedrockIndex);
        return contentIndex >= 0 ? { block: blocks[contentIndex]!, contentIndex } : undefined;
      };

      try {
        let commandInput = buildConverseCommandInput({ model, context, options });
        const replacedPayload = await options?.onPayload?.(commandInput, model);
        if (replacedPayload !== undefined) {
          commandInput = replacedPayload as ConverseStreamCommandInput;
        }

        const client = clientFactory({ region, profile });
        const command = new ConverseStreamCommand(commandInput);
        const response = await client.send(command, { abortSignal: options?.signal });

        if (response.$metadata?.requestId) {
          output.responseId = response.$metadata.requestId;
        }

        if (response.$metadata?.httpStatusCode !== undefined) {
          const headers: Record<string, string> = {};
          if (response.$metadata.requestId) {
            headers["x-amzn-requestid"] = response.$metadata.requestId;
          }
          await options?.onResponse?.(
            { status: response.$metadata.httpStatusCode, headers },
            model
          );
        }

        if (!response.stream) {
          throw new Error("Bedrock ConverseStream response did not include an event stream.");
        }

        started = true;
        eventStream.push({ type: "start", partial: output });

        for await (const chunk of response.stream) {
          if (options?.signal?.aborted) {
            throw new DOMException("Request aborted", "AbortError");
          }

          await options?.onProviderStreamEvent?.(chunk, model);

          if (chunk.contentBlockStart) {
            const bedrockIndex = chunk.contentBlockStart.contentBlockIndex ?? blocks.length;
            const toolUse = chunk.contentBlockStart.start?.toolUse;
            if (toolUse) {
              const block: StreamBlock = {
                type: "toolCall",
                id: toolUse.toolUseId ?? `tool_${bedrockIndex}`,
                name: toolUse.name ?? "unknown",
                arguments: {},
                bedrockIndex,
                partialJson: "",
              };
              const contentIndex = output.content.length;
              blocks.push(block);
              output.content.push(block);
              eventStream.push({ type: "toolcall_start", contentIndex, partial: output });
            }
          } else if (chunk.contentBlockDelta) {
            const bedrockIndex = chunk.contentBlockDelta.contentBlockIndex ?? 0;
            const delta = chunk.contentBlockDelta.delta;

            if (delta?.text !== undefined) {
              let entry = findBlockEntry(bedrockIndex);
              if (!entry) {
                const block: StreamBlock = {
                  type: "text",
                  text: "",
                  bedrockIndex,
                };
                const contentIndex = output.content.length;
                blocks.push(block);
                output.content.push(block);
                entry = { block, contentIndex };
                eventStream.push({ type: "text_start", contentIndex, partial: output });
              }
              if (entry.block.type === "text") {
                entry.block.text += delta.text;
                eventStream.push({
                  type: "text_delta",
                  contentIndex: entry.contentIndex,
                  delta: delta.text,
                  partial: output,
                });
              }
            } else if (delta?.toolUse?.input !== undefined) {
              const entry = findBlockEntry(bedrockIndex);
              if (entry && entry.block.type === "toolCall") {
                entry.block.partialJson = (entry.block.partialJson ?? "") + delta.toolUse.input;
                entry.block.arguments = toJsonObject(parseStreamingJson(entry.block.partialJson));
                eventStream.push({
                  type: "toolcall_delta",
                  contentIndex: entry.contentIndex,
                  delta: delta.toolUse.input,
                  partial: output,
                });
              }
            } else if (delta?.reasoningContent) {
              let entry = findBlockEntry(bedrockIndex);
              if (!entry) {
                const block: StreamBlock = {
                  type: "thinking",
                  thinking: "",
                  bedrockIndex,
                };
                const contentIndex = output.content.length;
                blocks.push(block);
                output.content.push(block);
                entry = { block, contentIndex };
                eventStream.push({ type: "thinking_start", contentIndex, partial: output });
              }
              if (entry.block.type === "thinking") {
                const reasoning = delta.reasoningContent;
                if (reasoning.text) {
                  entry.block.thinking += reasoning.text;
                  eventStream.push({
                    type: "thinking_delta",
                    contentIndex: entry.contentIndex,
                    delta: reasoning.text,
                    partial: output,
                  });
                }
                if (reasoning.signature) {
                  entry.block.thinkingSignature =
                    (entry.block.thinkingSignature ?? "") + reasoning.signature;
                }
                if (reasoning.redactedContent) {
                  entry.block.redacted = true;
                  entry.block.thinkingSignature = Buffer.from(reasoning.redactedContent).toString(
                    "base64"
                  );
                }
              }
            }
          } else if (chunk.contentBlockStop) {
            const bedrockIndex = chunk.contentBlockStop.contentBlockIndex ?? 0;
            const entry = findBlockEntry(bedrockIndex);
            if (entry) {
              if (entry.block.type === "text") {
                const cleanBlock: TextContent = { type: "text", text: entry.block.text };
                output.content[entry.contentIndex] = cleanBlock;
                eventStream.push({
                  type: "text_end",
                  contentIndex: entry.contentIndex,
                  content: cleanBlock.text,
                  partial: output,
                });
              } else if (entry.block.type === "thinking") {
                const cleanBlock: ThinkingContent = {
                  type: "thinking",
                  thinking: entry.block.thinking,
                  ...(entry.block.thinkingSignature
                    ? { thinkingSignature: entry.block.thinkingSignature }
                    : {}),
                  ...(entry.block.redacted ? { redacted: true } : {}),
                };
                output.content[entry.contentIndex] = cleanBlock;
                eventStream.push({
                  type: "thinking_end",
                  contentIndex: entry.contentIndex,
                  content: cleanBlock.thinking,
                  partial: output,
                });
              } else if (entry.block.type === "toolCall") {
                const rawJson = entry.block.partialJson?.trim() ?? "";
                let parsedArgs: JsonObject = {};
                let argumentsError: string | undefined;
                if (rawJson.length > 0) {
                  try {
                    parsedArgs = toJsonObject(JSON.parse(rawJson));
                  } catch (parseErr) {
                    argumentsError = `Invalid JSON tool arguments: ${String(parseErr)} (raw: ${rawJson})`;
                  }
                }
                const cleanToolCall: ToolCall = {
                  type: "toolCall",
                  id: entry.block.id,
                  name: entry.block.name,
                  arguments: parsedArgs,
                  ...(argumentsError ? { argumentsError } : {}),
                };
                output.content[entry.contentIndex] = cleanToolCall;
                eventStream.push({
                  type: "toolcall_end",
                  contentIndex: entry.contentIndex,
                  toolCall: cleanToolCall,
                  partial: output,
                });
              }
            }
          } else if (chunk.messageStop) {
            output.rawStopReason = chunk.messageStop.stopReason;
            output.stopReason = mapStopReason(chunk.messageStop.stopReason);
          } else if (chunk.metadata?.usage) {
            const u = chunk.metadata.usage;
            output.usage.input = u.inputTokens ?? 0;
            output.usage.output = u.outputTokens ?? 0;
            output.usage.cacheRead = u.cacheReadInputTokens ?? 0;
            output.usage.cacheWrite = u.cacheWriteInputTokens ?? 0;
            output.usage.totalTokens =
              u.totalTokens ??
              output.usage.input +
                output.usage.output +
                output.usage.cacheRead +
                output.usage.cacheWrite;
            output.usage.cost = calculateCost(model, output.usage);
          } else if (
            chunk.internalServerException ||
            chunk.modelStreamErrorException ||
            chunk.throttlingException ||
            chunk.validationException ||
            chunk.serviceUnavailableException
          ) {
            const streamErr =
              chunk.internalServerException ??
              chunk.modelStreamErrorException ??
              chunk.throttlingException ??
              chunk.validationException ??
              chunk.serviceUnavailableException;
            throw new Error(streamErr?.message ?? "Bedrock stream error");
          }
        }

        const terminalReason: Extract<StopReason, "stop" | "length" | "toolUse"> =
          output.stopReason === "toolUse" || output.stopReason === "length"
            ? output.stopReason
            : "stop";
        output.stopReason = terminalReason;

        eventStream.push({
          type: "done",
          reason: terminalReason,
          message: output,
        });
        eventStream.end();
      } catch (err) {
        const isAbort =
          options?.signal?.aborted === true ||
          (err instanceof Error && err.name === "AbortError");
        output.stopReason = isAbort ? "aborted" : "error";
        output.errorMessage = err instanceof Error ? err.message : String(err);

        if (!started) {
          // Pi allows terminating directly with error before start if setup failed.
          eventStream.push({
            type: "error",
            reason: output.stopReason,
            error: output,
          });
        } else {
          eventStream.push({
            type: "error",
            reason: output.stopReason,
            error: output,
          });
        }
        eventStream.end();
      }
    })();

    return eventStream;
  };
}

export function createBedrockProvider(
  config: BedrockBridgeConfig = {}
): Provider<typeof BEDROCK_CUSTOM_API> {
  const region = config.region ?? process.env.AWS_REGION ?? DEFAULT_BEDROCK_REGION;
  const profile = config.profile ?? process.env.AWS_PROFILE;
  const streamSimple = createBedrockStreamSimple({ ...config, region, profile });

  const sourceLabel = profile
    ? `AWS_PROFILE=${profile} (${region})`
    : `AWS credential chain (${region})`;

  return createProvider({
    id: BEDROCK_PROVIDER_ID,
    name: "Metriport AWS Bedrock",
    baseUrl: buildBedrockRuntimeBaseUrl(region),
    auth: {
      apiKey: {
        name: "AWS Bedrock IAM Profile",
        async check() {
          return { type: "api_key", source: sourceLabel };
        },
        async resolve() {
          return {
            auth: { baseUrl: buildBedrockRuntimeBaseUrl(region) },
            source: sourceLabel,
          };
        },
      },
    },
    models: getApprovedModels(region),
    api: {
      stream: streamSimple,
      streamSimple,
    },
  });
}
