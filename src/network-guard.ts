import fs from "node:fs";
import path from "node:path";
import dns from "node:dns";
import http2 from "node:http2";
import net from "node:net";

const AWS_REGION_PATTERN = "[a-z]{2}(?:-[a-z]+)+-\\d";

/**
 * Third-party LLM inference hosts that are permanently blocked even if someone
 * accidentally lists them in mcp.json or additionalAllowedHosts.
 */
export const BLOCKED_LLM_PROVIDER_HOSTS = new Set<string>([
  "api.anthropic.com",
  "claude.ai",
  "api.openai.com",
  "chatgpt.com",
  "generativelanguage.googleapis.com",
  "aiplatform.googleapis.com",
  "openrouter.ai",
  "api.x.ai",
  "api.mistral.ai",
  "api.groq.com",
  "api.deepseek.com",
  "api.together.xyz",
  "api.fireworks.ai",
  "api.cerebras.ai",
  "api.cohere.com",
  "api.perplexity.ai",
  "api-inference.huggingface.co",
  "router.huggingface.co",
  "ai-gateway.vercel.sh",
  "models.inference.ai.azure.com",
  "api.githubcopilot.com",
]);

/**
 * Companion OAuth / API hosts required during `/mcp` browser OAuth sign-in
 * and token refresh for well-known hosted MCP servers.
 */
const MCP_OAUTH_COMPANION_HOSTS: Record<string, readonly string[]> = {
  "mcp.linear.app": ["api.linear.app", "linear.app"],
  "mcp.slack.com": ["slack.com", "api.slack.com"],
};

export interface NetworkGuardOptions {
  /** Primary AWS region for Bedrock Runtime (e.g. "us-east-1"). */
  region: string;
  /** Allow AWS STS / IAM Identity Center (SSO) endpoints for AWS_PROFILE credential refresh. Default: true. */
  allowAwsAuthEndpoints?: boolean;
  /** Extra non-LLM hostnames to permit (for example, configured MCP servers). */
  additionalAllowedHosts?: readonly string[];
}

export interface NetworkGuardHandle {
  isHostAllowed(host: string): boolean;
  uninstall(): void;
}

const allowedHostnameCache = new Set<string>();
const resolvedAllowedIps = new Set<string>();

function normalizeHost(raw: string): string {
  return raw.trim().toLowerCase().replace(/^\[|\]$/g, "").replace(/\.$/, "");
}

function isBlockedLlmHost(normalizedHost: string): boolean {
  if (BLOCKED_LLM_PROVIDER_HOSTS.has(normalizedHost)) return true;
  if (normalizedHost.endsWith(".openai.azure.com")) return true;
  return false;
}

/**
 * Reads enabled HTTP MCP server URLs from `<agentDir>/mcp.json` and `<cwd>/.pi/mcp.json`
 * and returns the hostnames (plus OAuth partner hosts) that Layer 2 should permit.
 */
export function resolveAllowedMcpHostsFromConfig({
  agentDir,
  cwd,
}: {
  agentDir: string;
  cwd?: string;
}): string[] {
  const candidates = [
    path.join(agentDir, "mcp.json"),
    ...(cwd ? [path.join(cwd, ".pi", "mcp.json")] : []),
  ];

  const hosts = new Set<string>();

  for (const filePath of candidates) {
    if (!fs.existsSync(filePath)) continue;
    try {
      const parsed = JSON.parse(fs.readFileSync(filePath, "utf-8")) as {
        mcpServers?: Record<string, { url?: unknown; enabled?: unknown }>;
      };
      const servers = parsed.mcpServers;
      if (!servers || typeof servers !== "object") continue;

      for (const entry of Object.values(servers)) {
        if (!entry || typeof entry !== "object") continue;
        if (entry.enabled === false) continue;
        if (typeof entry.url !== "string" || !entry.url.trim()) continue;
        try {
          const hostname = normalizeHost(new URL(entry.url).hostname);
          if (!hostname || isBlockedLlmHost(hostname)) continue;
          hosts.add(hostname);
          for (const companion of MCP_OAUTH_COMPANION_HOSTS[hostname] ?? []) {
            hosts.add(normalizeHost(companion));
          }
        } catch {
          // Ignore malformed URLs; Pi's MCP config validator reports them.
        }
      }
    } catch {
      // Ignore unreadable/malformed mcp.json; Pi's MCP loader surfaces diagnostics.
    }
  }

  return [...hosts];
}

export function buildAllowedHostMatcher({
  region,
  allowAwsAuthEndpoints = true,
  additionalAllowedHosts = [],
}: NetworkGuardOptions): (host: string) => boolean {
  const normalizedRegion = normalizeHost(region);
  const exactAllowed = new Set<string>([
    `bedrock-runtime.${normalizedRegion}.amazonaws.com`,
    `bedrock-runtime-fips.${normalizedRegion}.amazonaws.com`,
  ]);

  for (const host of additionalAllowedHosts) {
    const normalized = normalizeHost(host);
    if (normalized && !isBlockedLlmHost(normalized)) {
      exactAllowed.add(normalized);
    }
  }

  const patterns: RegExp[] = [];
  if (allowAwsAuthEndpoints) {
    exactAllowed.add("sts.amazonaws.com");
    patterns.push(
      new RegExp(`^sts\\.${AWS_REGION_PATTERN}\\.amazonaws\\.com$`),
      new RegExp(`^portal\\.sso\\.${AWS_REGION_PATTERN}\\.amazonaws\\.com$`),
      new RegExp(`^oidc\\.${AWS_REGION_PATTERN}\\.amazonaws\\.com$`),
      new RegExp(`^sso\\.${AWS_REGION_PATTERN}\\.amazonaws\\.com$`)
    );
  }

  return function isHostAllowed(host: string): boolean {
    const normalized = normalizeHost(host);
    if (!normalized) return false;
    if (isBlockedLlmHost(normalized)) return false;
    if (exactAllowed.has(normalized)) return true;
    return patterns.some((re) => re.test(normalized));
  };
}

function extractUrlHost(input: unknown): string | undefined {
  if (typeof input === "string") {
    try {
      return new URL(input).hostname;
    } catch {
      return undefined;
    }
  }
  if (input instanceof URL) {
    return input.hostname;
  }
  if (typeof Request !== "undefined" && input instanceof Request) {
    try {
      return new URL(input.url).hostname;
    } catch {
      return undefined;
    }
  }
  return undefined;
}

function blockedError(layer: string, target: string): Error {
  const err = new Error(
    `[BAA Network Guard] Blocked outbound ${layer} connection to disallowed host "${target}". Only AWS Bedrock and allowlisted MCP endpoints are permitted.`
  );
  err.name = "BedrockEgressBlockedError";
  return err;
}

let activeGuard: NetworkGuardHandle | undefined;

/**
 * Installs an in-process outbound network egress allowlist across:
 *   1. globalThis.fetch
 *   2. node:http2.connect
 *   3. node:dns.lookup (and tracks resolved IPs of allowed hosts)
 *   4. node:net.Socket.prototype.connect (catches http, https, tls, undici, raw TCP)
 *
 * Local Unix domain sockets (IPC) are left untouched; all TCP/HTTP(S)/HTTP2 traffic
 * to any non-allowlisted host or raw IP is forcefully rejected, and third-party LLM
 * hosts can never be allowlisted.
 */
export function installAwsBedrockNetworkGuard(
  options: NetworkGuardOptions
): NetworkGuardHandle {
  if (activeGuard) {
    activeGuard.uninstall();
  }

  const isHostAllowed = buildAllowedHostMatcher(options);
  allowedHostnameCache.clear();
  resolvedAllowedIps.clear();

  const origFetch = globalThis.fetch;
  const origHttp2Connect = http2.connect;
  const origSocketConnect = net.Socket.prototype.connect;
  const origDnsLookup = dns.lookup;

  // 1. Guard globalThis.fetch
  globalThis.fetch = function guardedFetch(
    input: Parameters<typeof fetch>[0],
    init?: Parameters<typeof fetch>[1]
  ): ReturnType<typeof fetch> {
    const host = extractUrlHost(input);
    if (!host || !isHostAllowed(host)) {
      return Promise.reject(blockedError("fetch", host ?? String(input)));
    }
    allowedHostnameCache.add(normalizeHost(host));
    return origFetch.call(globalThis, input, init);
  };

  // 2. Guard node:http2.connect (used by @aws-sdk/client-bedrock-runtime NodeHttp2Handler)
  http2.connect = function guardedHttp2Connect(
    authority: string | URL,
    ...rest: unknown[]
  ): ReturnType<typeof http2.connect> {
    const host = extractUrlHost(authority);
    if (!host || !isHostAllowed(host)) {
      throw blockedError("http2", host ?? String(authority));
    }
    allowedHostnameCache.add(normalizeHost(host));
    return (origHttp2Connect as (...args: unknown[]) => ReturnType<typeof http2.connect>).call(
      http2,
      authority,
      ...rest
    );
  } as typeof http2.connect;

  // 3. Guard dns.lookup so non-allowlisted hostnames cannot even be resolved, and record IPs of allowed hosts
  const wrappedDnsLookup = function guardedDnsLookup(
    hostname: string,
    ...rest: unknown[]
  ): void {
    const normalized = normalizeHost(hostname);
    const cb = rest[rest.length - 1];
    const hasCallback = typeof cb === "function";

    if (!net.isIP(normalized) && !isHostAllowed(normalized)) {
      const err = blockedError("dns", hostname);
      if (hasCallback) {
        queueMicrotask(() => (cb as (e: Error) => void)(err));
        return;
      }
      throw err;
    }

    if (hasCallback) {
      const origCb = cb as (
        err: NodeJS.ErrnoException | null,
        address: string | dns.LookupAddress[],
        family?: number
      ) => void;
      const wrappedArgs = [
        ...rest.slice(0, -1),
        (
          err: NodeJS.ErrnoException | null,
          address: string | dns.LookupAddress[],
          family?: number
        ) => {
          if (!err) {
            if (Array.isArray(address)) {
              for (const entry of address) {
                if (entry?.address) resolvedAllowedIps.add(normalizeHost(entry.address));
              }
            } else if (typeof address === "string") {
              resolvedAllowedIps.add(normalizeHost(address));
            }
          }
          origCb(err, address, family);
        },
      ];
      (origDnsLookup as (...args: unknown[]) => void).call(dns, hostname, ...wrappedArgs);
      return;
    }

    (origDnsLookup as (...args: unknown[]) => void).call(dns, hostname, ...rest);
  };
  (dns as { lookup: typeof dns.lookup }).lookup = wrappedDnsLookup as typeof dns.lookup;

  // 4. Guard net.Socket.prototype.connect (catches http, https, tls, WebSocket, undici, raw TCP)
  net.Socket.prototype.connect = function guardedSocketConnect(
    this: net.Socket,
    ...args: unknown[]
  ): net.Socket {
    const first = args[0];
    let opts: Record<string, unknown> | undefined;

    if (Array.isArray(first) && typeof first[0] === "object" && first[0] !== null) {
      opts = first[0] as Record<string, unknown>;
    } else if (typeof first === "object" && first !== null) {
      opts = first as Record<string, unknown>;
    } else if (typeof first === "number") {
      const hostArg = typeof args[1] === "string" ? args[1] : "127.0.0.1";
      opts = { port: first, host: hostArg };
    }

    // Allow local IPC / Unix domain sockets (path-based, no TCP port).
    if (opts && typeof opts.path === "string" && opts.port === undefined) {
      return (origSocketConnect as (...a: unknown[]) => net.Socket).apply(this, args);
    }

    const hostCandidate =
      (typeof opts?.servername === "string" && opts.servername) ||
      (typeof opts?.host === "string" && opts.host) ||
      undefined;

    if (hostCandidate) {
      const normalized = normalizeHost(hostCandidate);
      const allowed = net.isIP(normalized)
        ? resolvedAllowedIps.has(normalized)
        : isHostAllowed(normalized);

      if (!allowed) {
        throw blockedError("tcp", hostCandidate);
      }
    }

    return (origSocketConnect as (...a: unknown[]) => net.Socket).apply(this, args);
  } as typeof net.Socket.prototype.connect;

  const handle: NetworkGuardHandle = {
    isHostAllowed,
    uninstall() {
      globalThis.fetch = origFetch;
      http2.connect = origHttp2Connect;
      net.Socket.prototype.connect = origSocketConnect;
      (dns as { lookup: typeof dns.lookup }).lookup = origDnsLookup;
      allowedHostnameCache.clear();
      resolvedAllowedIps.clear();
      if (activeGuard === handle) {
        activeGuard = undefined;
      }
    },
  };

  activeGuard = handle;
  return handle;
}
