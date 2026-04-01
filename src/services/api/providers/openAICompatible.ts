import Anthropic from '@anthropic-ai/sdk'

type AnthropicMessageParam = {
  role: 'assistant' | 'user'
  content: string | Array<Record<string, unknown>>
}

type AnthropicTool = {
  name: string
  description?: string
  input_schema?: Record<string, unknown>
}

type AnthropicToolChoice =
  | { type: 'auto' | 'any' | 'none' }
  | { type: 'tool'; name: string }

type AnthropicMessageCreateParams = {
  model: string
  system?: string | Array<Record<string, unknown>>
  messages: AnthropicMessageParam[]
  tools?: AnthropicTool[]
  tool_choice?: AnthropicToolChoice
  stream?: boolean
  max_tokens: number
  stop_sequences?: string[]
  temperature?: number
  output_config?: {
    format?: {
      type?: string
      [key: string]: unknown
    }
  }
}

type RequestOptions = {
  headers?: HeadersInit
  signal?: AbortSignal
  timeout?: number
}

type OpenAIMessage = {
  role: 'assistant' | 'system' | 'tool' | 'user'
  content?: null | string
  tool_call_id?: string
  tool_calls?: Array<{
    id: string
    type: 'function'
    function: {
      name: string
      arguments: string
    }
  }>
}

type OpenAIChatCompletionResponse = {
  id?: string
  choices?: Array<{
    finish_reason?: null | string
    message?: {
      content?: null | string
      tool_calls?: Array<{
        id?: string
        function?: {
          name?: string
          arguments?: string
        }
      }>
    }
  }>
  usage?: {
    prompt_tokens?: number
    completion_tokens?: number
    total_tokens?: number
  }
}

type OpenAIStreamChunk = {
  id?: string
  choices?: Array<{
    finish_reason?: null | string
    delta?: {
      content?: string
      tool_calls?: Array<{
        index?: number
        id?: string
        function?: {
          name?: string
          arguments?: string
        }
      }>
    }
  }>
  usage?: {
    prompt_tokens?: number
    completion_tokens?: number
    total_tokens?: number
  }
}

type OpenAICompatibleClientOptions = {
  apiKey: string
  baseURL: string
  defaultHeaders?: Record<string, string>
  fetch?: typeof fetch
  providerName: string
}

type OpenAICompatibleStreamResponse = {
  data: AsyncIterable<Record<string, unknown>>
  request_id: null | string
  response: Response
}

function toText(value: unknown): string {
  if (typeof value === 'string') {
    return value
  }
  return ''
}

function extractTextBlocks(
  content: string | Array<Record<string, unknown>> | undefined,
): string {
  if (typeof content === 'string') {
    return content
  }
  if (!Array.isArray(content)) {
    return ''
  }

  const parts: string[] = []
  for (const block of content) {
    if (block.type === 'text') {
      const text = toText(block.text)
      if (text) {
        parts.push(text)
      }
      continue
    }

    if (block.type === 'tool_result') {
      const resultText =
        typeof block.content === 'string'
          ? block.content
          : extractTextBlocks(
              Array.isArray(block.content)
                ? (block.content as Array<Record<string, unknown>>)
                : undefined,
            )
      if (resultText) {
        parts.push(resultText)
      }
    }
  }

  return parts.join('\n\n')
}

function normalizeSystemPrompt(
  system: AnthropicMessageCreateParams['system'],
): string | undefined {
  if (!system) {
    return undefined
  }
  if (typeof system === 'string') {
    return system
  }
  const text = extractTextBlocks(system)
  return text || undefined
}

function stringifyToolInput(input: unknown): string {
  if (typeof input === 'string') {
    return input
  }
  return JSON.stringify(input ?? {})
}

function parseToolInput(input: string): Record<string, unknown> {
  if (!input.trim()) {
    return {}
  }
  try {
    const parsed = JSON.parse(input)
    return parsed && typeof parsed === 'object' ? parsed : {}
  } catch {
    return { raw: input }
  }
}

function mapAnthropicMessagesToOpenAI(
  params: AnthropicMessageCreateParams,
): OpenAIMessage[] {
  const result: OpenAIMessage[] = []
  const systemPrompt = normalizeSystemPrompt(params.system)
  if (systemPrompt) {
    result.push({ role: 'system', content: systemPrompt })
  }

  for (const message of params.messages) {
    const content = Array.isArray(message.content) ? message.content : undefined
    if (!content) {
      result.push({
        role: message.role,
        content: typeof message.content === 'string' ? message.content : '',
      })
      continue
    }

    if (message.role === 'user') {
      const userText: string[] = []
      for (const block of content) {
        if (block.type === 'text') {
          const text = toText(block.text)
          if (text) {
            userText.push(text)
          }
          continue
        }

        if (block.type === 'tool_result') {
          const toolResultText =
            typeof block.content === 'string'
              ? block.content
              : extractTextBlocks(
                  Array.isArray(block.content)
                    ? (block.content as Array<Record<string, unknown>>)
                    : undefined,
                )
          result.push({
            role: 'tool',
            tool_call_id: toText(block.tool_use_id),
            content: toolResultText || '',
          })
        }
      }

      if (userText.length > 0) {
        result.push({ role: 'user', content: userText.join('\n\n') })
      }
      continue
    }

    const assistantText: string[] = []
    const toolCalls: NonNullable<OpenAIMessage['tool_calls']> = []
    for (const block of content) {
      if (block.type === 'text') {
        const text = toText(block.text)
        if (text) {
          assistantText.push(text)
        }
        continue
      }

      if (block.type === 'tool_use') {
        toolCalls.push({
          id: toText(block.id) || crypto.randomUUID(),
          type: 'function',
          function: {
            name: toText(block.name),
            arguments: stringifyToolInput(block.input),
          },
        })
      }
    }

    if (assistantText.length > 0 || toolCalls.length > 0) {
      result.push({
        role: 'assistant',
        content: assistantText.length > 0 ? assistantText.join('\n\n') : null,
        ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
      })
    }
  }

  return result
}

function mapAnthropicToolsToOpenAI(
  tools: AnthropicTool[] | undefined,
): Array<Record<string, unknown>> | undefined {
  if (!tools || tools.length === 0) {
    return undefined
  }
  return tools.map(tool => ({
    type: 'function',
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.input_schema ?? {
        type: 'object',
        properties: {},
      },
    },
  }))
}

function mapToolChoice(
  toolChoice: AnthropicToolChoice | undefined,
): Record<string, unknown> | string | undefined {
  if (!toolChoice) {
    return undefined
  }

  if (toolChoice.type === 'auto' || toolChoice.type === 'none') {
    return toolChoice.type
  }
  if (toolChoice.type === 'any') {
    return 'required'
  }
  return {
    type: 'function',
    function: {
      name: toolChoice.name,
    },
  }
}

function mapFinishReason(
  finishReason: null | string | undefined,
): null | string {
  switch (finishReason) {
    case 'length':
      return 'max_tokens'
    case 'tool_calls':
      return 'tool_use'
    case 'stop':
      return 'end_turn'
    default:
      return 'end_turn'
  }
}

function mapUsage(
  usage: OpenAIChatCompletionResponse['usage'] | OpenAIStreamChunk['usage'],
): Record<string, number> {
  return {
    input_tokens: usage?.prompt_tokens ?? 0,
    output_tokens: usage?.completion_tokens ?? 0,
    cache_creation_input_tokens: 0,
    cache_read_input_tokens: 0,
  }
}

function mapOpenAIResponseToAnthropic(
  data: OpenAIChatCompletionResponse,
  model: string,
  requestId: null | string,
): Record<string, unknown> {
  const choice = data.choices?.[0]
  const message = choice?.message
  const content: Array<Record<string, unknown>> = []

  if (message?.content) {
    content.push({
      type: 'text',
      text: message.content,
    })
  }

  for (const toolCall of message?.tool_calls ?? []) {
    const args = toolCall.function?.arguments ?? '{}'
    content.push({
      type: 'tool_use',
      id: toolCall.id ?? crypto.randomUUID(),
      name: toolCall.function?.name ?? 'tool',
      input: parseToolInput(args),
    })
  }

  return {
    id: data.id ?? crypto.randomUUID(),
    type: 'message',
    role: 'assistant',
    model,
    content,
    stop_reason: mapFinishReason(choice?.finish_reason),
    stop_sequence: null,
    usage: mapUsage(data.usage),
    _request_id: requestId ?? undefined,
  }
}

function createRequestBody(params: AnthropicMessageCreateParams): Record<string, unknown> {
  const body: Record<string, unknown> = {
    model: params.model,
    messages: mapAnthropicMessagesToOpenAI(params),
    max_tokens: params.max_tokens,
    stream: !!params.stream,
  }

  const tools = mapAnthropicToolsToOpenAI(params.tools)
  const toolChoice = mapToolChoice(params.tool_choice)
  const systemPrompt = normalizeSystemPrompt(params.system)

  if (systemPrompt && body.messages instanceof Array) {
    body.messages = body.messages
  }
  if (tools) {
    body.tools = tools
  }
  if (toolChoice) {
    body.tool_choice = toolChoice
  }
  if (params.stop_sequences?.length) {
    body.stop = params.stop_sequences
  }
  if (params.temperature !== undefined) {
    body.temperature = params.temperature
  }
  if (params.stream) {
    body.stream_options = { include_usage: true }
  }
  if (params.output_config?.format?.type === 'json') {
    body.response_format = { type: 'json_object' }
  }

  return body
}

async function readJsonResponse(
  response: Response,
  providerName: string,
): Promise<OpenAIChatCompletionResponse> {
  const text = await response.text()
  if (!response.ok) {
    throw new Error(`${providerName} API error (${response.status}): ${text}`)
  }
  if (!text) {
    throw new Error(`${providerName} API error: empty response body`)
  }
  return JSON.parse(text) as OpenAIChatCompletionResponse
}

function mergeSignals(
  signal: AbortSignal | undefined,
  timeoutMs: number | undefined,
): { cleanup: () => void; signal: AbortSignal | undefined } {
  const envTimeoutMs = parseInt(
    process.env.API_TIMEOUT_MS || String(600 * 1000),
    10,
  )
  const effectiveTimeoutMs =
    timeoutMs ?? (Number.isNaN(envTimeoutMs) ? undefined : envTimeoutMs)

  if (!signal && !effectiveTimeoutMs) {
    return { signal: undefined, cleanup: () => {} }
  }

  const controller = new AbortController()
  let timeout: ReturnType<typeof setTimeout> | undefined

  const abort = () => controller.abort()
  if (signal) {
    if (signal.aborted) {
      controller.abort()
    } else {
      signal.addEventListener('abort', abort, { once: true })
    }
  }
  if (effectiveTimeoutMs) {
    timeout = setTimeout(() => controller.abort(), effectiveTimeoutMs)
  }

  return {
    signal: controller.signal,
    cleanup: () => {
      if (timeout) {
        clearTimeout(timeout)
      }
      if (signal) {
        signal.removeEventListener('abort', abort)
      }
    },
  }
}

async function* parseSSE(response: Response): AsyncGenerator<string> {
  const body = response.body
  if (!body) {
    throw new Error('Streaming response body is missing')
  }

  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) {
      break
    }
    buffer += decoder.decode(value, { stream: true })

    while (true) {
      const separatorMatch = buffer.match(/\r?\n\r?\n/)
      const separatorIndex = separatorMatch?.index ?? -1
      if (separatorIndex === -1) {
        break
      }
      const separatorLength = separatorMatch?.[0].length ?? 0
      const rawEvent = buffer.slice(0, separatorIndex)
      buffer = buffer.slice(separatorIndex + separatorLength)

      const dataLines = rawEvent
        .split(/\r?\n/)
        .filter(line => line.startsWith('data:'))
        .map(line => line.slice(5).trim())

      if (dataLines.length === 0) {
        continue
      }

      const data = dataLines.join('\n')
      if (data === '[DONE]') {
        return
      }

      yield data
    }
  }

  buffer += decoder.decode()
}

class OpenAICompatibleStreamRequest {
  constructor(
    private readonly execute: () => Promise<OpenAICompatibleStreamResponse>,
  ) {}

  withResponse(): Promise<OpenAICompatibleStreamResponse> {
    return this.execute()
  }
}

export function createOpenAICompatibleClient(
  opts: OpenAICompatibleClientOptions,
): Anthropic {
  const fetchImpl = opts.fetch ?? globalThis.fetch

  async function executeNonStreaming(
    params: AnthropicMessageCreateParams,
    requestOptions?: RequestOptions,
  ): Promise<Record<string, unknown>> {
    const mergedHeaders = {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${opts.apiKey}`,
      ...opts.defaultHeaders,
      ...(requestOptions?.headers
        ? Object.fromEntries(new Headers(requestOptions.headers).entries())
        : {}),
    }
    const mergedSignal = mergeSignals(
      requestOptions?.signal,
      requestOptions?.timeout,
    )

    try {
      const response = await fetchImpl(`${opts.baseURL}/chat/completions`, {
        method: 'POST',
        headers: mergedHeaders,
        body: JSON.stringify(createRequestBody(params)),
        signal: mergedSignal.signal,
      })
      const data = await readJsonResponse(response, opts.providerName)
      const requestId = response.headers.get('x-request-id')
      return mapOpenAIResponseToAnthropic(data, params.model, requestId)
    } finally {
      mergedSignal.cleanup()
    }
  }

  function executeStreaming(
    params: AnthropicMessageCreateParams,
    requestOptions?: RequestOptions,
  ): OpenAICompatibleStreamRequest {
    return new OpenAICompatibleStreamRequest(async () => {
      const mergedHeaders = {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${opts.apiKey}`,
        ...opts.defaultHeaders,
        ...(requestOptions?.headers
          ? Object.fromEntries(new Headers(requestOptions.headers).entries())
          : {}),
      }
      const mergedSignal = mergeSignals(
        requestOptions?.signal,
        requestOptions?.timeout,
      )

      try {
        const response = await fetchImpl(`${opts.baseURL}/chat/completions`, {
          method: 'POST',
          headers: mergedHeaders,
          body: JSON.stringify(createRequestBody(params)),
          signal: mergedSignal.signal,
        })

        if (!response.ok) {
          const text = await response.text()
          throw new Error(
            `${opts.providerName} API error (${response.status}): ${text}`,
          )
        }

        const requestId = response.headers.get('x-request-id')
        const stream = (async function* (): AsyncGenerator<
          Record<string, unknown>
        > {
          const messageId = crypto.randomUUID()
          const usage = {
            input_tokens: 0,
            output_tokens: 0,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
          }
          let finishReason: null | string = null
          let nextBlockIndex = 0
          let textBlockIndex: number | undefined
          const toolBlocks = new Map<
            number,
            {
              blockIndex: number
              id: string
              name: string
              started: boolean
            }
          >()

          yield {
            type: 'message_start',
            message: {
              id: messageId,
              type: 'message',
              role: 'assistant',
              model: params.model,
              content: [],
              stop_reason: null,
              stop_sequence: null,
              usage,
            },
          }

          for await (const rawChunk of parseSSE(response)) {
            const chunk = JSON.parse(rawChunk) as OpenAIStreamChunk
            const choice = chunk.choices?.[0]
            const delta = choice?.delta

            if (chunk.usage) {
              Object.assign(usage, mapUsage(chunk.usage))
            }
            if (choice?.finish_reason) {
              finishReason = mapFinishReason(choice.finish_reason)
            }

            if (delta?.content) {
              if (textBlockIndex === undefined) {
                textBlockIndex = nextBlockIndex++
                yield {
                  type: 'content_block_start',
                  index: textBlockIndex,
                  content_block: {
                    type: 'text',
                    text: '',
                  },
                }
              }
              yield {
                type: 'content_block_delta',
                index: textBlockIndex,
                delta: {
                  type: 'text_delta',
                  text: delta.content,
                },
              }
            }

            for (const toolDelta of delta?.tool_calls ?? []) {
              const callIndex = toolDelta.index ?? 0
              let state = toolBlocks.get(callIndex)
              if (!state) {
                state = {
                  blockIndex: nextBlockIndex++,
                  id: toolDelta.id ?? crypto.randomUUID(),
                  name: toolDelta.function?.name ?? 'tool',
                  started: false,
                }
                toolBlocks.set(callIndex, state)
              } else {
                if (toolDelta.id) {
                  state.id = toolDelta.id
                }
                if (toolDelta.function?.name) {
                  state.name = toolDelta.function.name
                }
              }

              if (!state.started) {
                state.started = true
                yield {
                  type: 'content_block_start',
                  index: state.blockIndex,
                  content_block: {
                    type: 'tool_use',
                    id: state.id,
                    name: state.name,
                    input: {},
                  },
                }
              }

              const partialJson = toolDelta.function?.arguments
              if (partialJson) {
                yield {
                  type: 'content_block_delta',
                  index: state.blockIndex,
                  delta: {
                    type: 'input_json_delta',
                    partial_json: partialJson,
                  },
                }
              }
            }
          }

          if (textBlockIndex !== undefined) {
            yield {
              type: 'content_block_stop',
              index: textBlockIndex,
            }
          }

          for (const state of [...toolBlocks.values()].sort(
            (a, b) => a.blockIndex - b.blockIndex,
          )) {
            if (!state.started) {
              continue
            }
            yield {
              type: 'content_block_stop',
              index: state.blockIndex,
            }
          }

          yield {
            type: 'message_delta',
            delta: {
              stop_reason: finishReason ?? 'end_turn',
              stop_sequence: null,
            },
            usage,
          }
          yield {
            type: 'message_stop',
          }
        })()

        return {
          data: stream,
          request_id: requestId,
          response,
        }
      } finally {
        mergedSignal.cleanup()
      }
    })
  }

  const client = {
    beta: {
      messages: {
        create(
          params: AnthropicMessageCreateParams,
          requestOptions?: RequestOptions,
        ) {
          if (params.stream) {
            return executeStreaming(params, requestOptions)
          }
          return executeNonStreaming(params, requestOptions)
        },
      },
    },
  }

  return client as unknown as Anthropic
}
