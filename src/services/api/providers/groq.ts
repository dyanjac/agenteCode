import Anthropic from '@anthropic-ai/sdk'
import { request as httpRequest } from 'http'
import { request as httpsRequest } from 'https'
import { createOpenAICompatibleClient } from './openAICompatible.js'

const DEFAULT_GROQ_BASE_URL = 'https://api.groq.com/openai/v1'

export function getGroqBaseUrl(): string {
  return process.env.GROQ_BASE_URL || DEFAULT_GROQ_BASE_URL
}

export function getGroqApiKey(): string | undefined {
  return process.env.GROQ_API_KEY
}

export function hasGroqApiKey(): boolean {
  return !!getGroqApiKey()
}

export function getDefaultGroqModel(): string {
  return process.env.GROQ_MODEL || 'llama-3.3-70b-versatile'
}

export function createGroqClient(opts: {
  defaultHeaders?: Record<string, string>
  fetch?: typeof fetch
}): Anthropic {
  const apiKey = getGroqApiKey()
  if (!apiKey) {
    throw new Error(
      'GROQ_API_KEY is required when CLAUDE_CODE_USE_GROQ is enabled.',
    )
  }

  return createOpenAICompatibleClient({
    apiKey,
    baseURL: getGroqBaseUrl(),
    defaultHeaders: opts.defaultHeaders,
    fetch: opts.fetch,
    providerName: 'Groq',
  })
}

export async function runDirectGroqQuery(opts: {
  prompt: string
  system?: string
  model?: string
  maxTokens?: number
  signal?: AbortSignal
}): Promise<string> {
  const apiKey = getGroqApiKey()
  if (!apiKey) {
    throw new Error(
      'GROQ_API_KEY is required when CLAUDE_CODE_USE_GROQ is enabled.',
    )
  }

  const model = opts.model || getDefaultGroqModel()
  const maxTokens = opts.maxTokens ?? 1024
  const body = {
    model,
    messages: [
      ...(opts.system
        ? [{ role: 'system' as const, content: opts.system }]
        : []),
      { role: 'user' as const, content: opts.prompt },
    ],
    max_tokens: maxTokens,
    stream: false,
  }

  const envTimeoutMs = parseInt(
    process.env.API_TIMEOUT_MS || String(600 * 1000),
    10,
  )
  const timeoutMs = Number.isNaN(envTimeoutMs) ? 600_000 : envTimeoutMs
  const url = new URL(`${getGroqBaseUrl()}/chat/completions`)
  const requestImpl = url.protocol === 'http:' ? httpRequest : httpsRequest

  const text = await new Promise<string>((resolve, reject) => {
    const req = requestImpl(
      {
        protocol: url.protocol,
        hostname: url.hostname,
        port: url.port || undefined,
        path: `${url.pathname}${url.search}`,
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
        },
      },
      res => {
        const chunks: Buffer[] = []
        res.on('data', chunk => {
          chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk))
        })
        res.on('end', () => {
          const responseText = Buffer.concat(chunks).toString('utf8')
          const statusCode = res.statusCode ?? 0
          if (statusCode < 200 || statusCode >= 300) {
            reject(new Error(`Groq API error (${statusCode}): ${responseText}`))
            return
          }
          resolve(responseText)
        })
      },
    )

    const cleanupAbort = () => {
      req.destroy(new Error('Groq request aborted'))
    }

    req.setTimeout(timeoutMs, () => {
      req.destroy(new Error(`Groq request timed out after ${timeoutMs}ms`))
    })
    req.on('error', reject)

    if (opts.signal) {
      if (opts.signal.aborted) {
        cleanupAbort()
      } else {
        opts.signal.addEventListener('abort', cleanupAbort, { once: true })
        req.on('close', () => {
          opts.signal?.removeEventListener('abort', cleanupAbort)
        })
      }
    }

    req.write(JSON.stringify(body))
    req.end()
  })

  const parsed = JSON.parse(text) as {
    choices?: Array<{
      message?: {
        content?: string | null
      }
    }>
  }

  return parsed.choices?.[0]?.message?.content?.trim() || ''
}
