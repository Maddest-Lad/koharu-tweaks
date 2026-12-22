'use client'

import { useQuery } from '@tanstack/react-query'
import { create } from 'zustand'

import {
  commands,
  type AgentUpdate,
  type ChatInfo,
  type Entry,
  type Event,
  type Transcript,
  type Selection,
  type Workflow,
} from '@koharu/ipc/protocol'

import i18n from './i18n'
import { queryClient, refresh } from './queries'

/** The transcript is local to the project. Model context may be much shorter. */
export type Part =
  | { type: 'continuing'; attempt: number; limit: number }
  | { type: 'text'; text: string }
  | { type: 'revisited'; blocks: unknown }
  | { type: 'damaged' }
  | { type: 'thinking'; text: string; started: number; ended: number | null }
  | {
      type: 'tool'
      call: number
      tool: string
      arguments: unknown
      result?: unknown
      state: 'running' | 'done' | 'failed' | 'cancelled'
      error: string | null
    }

export type Turn =
  | { id: string; role: 'user'; run: string; text: string }
  | {
      id: string
      role: 'assistant'
      parts: Part[]
      state:
        | 'running'
        | 'done'
        | 'failed'
        | 'cancelled'
        | 'repetition'
        | 'output_limit'
        | 'review_paused'
      tokens?: number | null
      model?: string
      error?: string
    }

interface Conversation {
  recovery: Transcript['recovery']
  session: string | null
  id: string | null
  model: string | null
  chats: ChatInfo[]
  turns: Turn[]
  editing: { run: string; text: string; error?: string } | null
  prompt: string
  workflow: Workflow | null
  through: number
  first: number | null
  older: boolean
  loading: boolean
  unsaved: string | null
  submitting: number
}

export const useConversation = create<Conversation>()(() => ({
  recovery: null,
  session: null,
  id: null,
  model: null,
  chats: [],
  turns: [],
  editing: null,
  prompt: '',
  workflow: null,
  through: 0,
  first: null,
  older: false,
  loading: false,
  unsaved: null,
  submitting: 0,
}))

export function useAgentProgress(session: string | null) {
  return useQuery({
    queryKey: ['agentProgress', session],
    enabled: !!session,
    gcTime: 0,
    queryFn: () => commands.getAgentProgress(session!),
  })
}

export function refreshAgentProgress() {
  const { session } = useConversation.getState()
  if (!session) return
  const queryKey = ['agentProgress', session]
  // A read already in flight may predate this edit or receipt.
  void queryClient.cancelQueries({ queryKey }).then(() => refresh(queryKey))
}

function settle(parts: Part[], at: number, interrupted = false): Part[] {
  return parts.map((part) => {
    if (part.type === 'thinking' && part.ended === null) return { ...part, ended: at }
    if (interrupted && part.type === 'tool' && part.state === 'running')
      return { ...part, state: 'cancelled' }
    return part
  })
}

function told(parts: Part[], event: Event, at: number): Part[] {
  const last = parts.at(-1)
  switch (event.type) {
    case 'context_used':
      return parts
    case 'continuing':
      return [...settle(parts, at, true), event]
    case 'text':
      return last?.type === 'text'
        ? [...parts.slice(0, -1), { ...last, text: last.text + event.delta }]
        : [...settle(parts, at), { type: 'text', text: event.delta }]
    case 'revisited':
      return [...settle(parts, at), { type: 'revisited', blocks: event.blocks }]
    case 'reasoning':
      return last?.type === 'thinking' && last.ended === null
        ? [...parts.slice(0, -1), { ...last, text: last.text + event.delta }]
        : [...parts, { type: 'thinking', text: event.delta, started: at, ended: null }]
    case 'tool_input': {
      // Negative IDs distinguish streamed arguments from dispatched effects.
      const call = -1 - event.part
      if (event.tool)
        return [
          ...settle(parts, at),
          {
            type: 'tool',
            call,
            tool: event.tool,
            arguments: event.delta,
            state: 'running',
            error: null,
          },
        ]
      const index = parts.findLastIndex((part) => part.type === 'tool' && part.call === call)
      return parts.map((part, i) =>
        part.type === 'tool' && i === index
          ? { ...part, arguments: String(part.arguments) + event.delta }
          : part,
      )
    }
    case 'tool_started': {
      const draft = parts.findIndex(
        (part) =>
          part.type === 'tool' &&
          part.tool === event.tool &&
          part.call < 0 &&
          part.state === 'running',
      )
      if (draft >= 0)
        return parts.map((part, i) =>
          i === draft && part.type === 'tool'
            ? { ...part, call: event.call, arguments: event.arguments }
            : part,
        )
      return [
        ...settle(parts, at),
        {
          type: 'tool',
          call: event.call,
          tool: event.tool,
          arguments: event.arguments,
          state: 'running',
          error: null,
        },
      ]
    }
    case 'tool_finished':
      return parts.map((part) =>
        part.type === 'tool' && part.call === event.call
          ? {
              ...part,
              result: event.result,
              state: event.error ? 'failed' : 'done',
              error: event.error,
            }
          : part,
      )
  }
}

function append(turns: Turn[], { event, run, at }: Entry): Turn[] {
  if (event.type === 'sent') {
    return [
      ...turns,
      { id: run + '-user', role: 'user', run, text: event.prompt },
      { id: run, role: 'assistant', parts: [], state: 'running', model: event.model },
    ]
  }
  if (event.type === 'damaged' && !turns.some((turn) => turn.id === run))
    return [
      ...turns,
      { role: 'assistant', id: run, parts: [{ type: 'damaged' }], state: 'cancelled' },
    ]
  return turns.map((turn) => {
    if (turn.role !== 'assistant' || turn.id !== run) return turn
    if (event.type === 'damaged') return { ...turn, parts: [...turn.parts, { type: 'damaged' }] }
    if (event.type === 'event') {
      if (event.event.type === 'context_used') return { ...turn, tokens: event.event.tokens }
      return { ...turn, parts: told(turn.parts, event.event, at) }
    }
    const parts = settle(turn.parts, at, true)
    if (event.type === 'completed') {
      // Some providers return their last answer only at settlement.
      if (event.answer && parts.at(-1)?.type !== 'text')
        parts.push({ type: 'text', text: event.answer })
      return { ...turn, parts, state: 'done' }
    }
    if (
      event.type === 'repetition' ||
      event.type === 'output_limit' ||
      event.type === 'review_paused'
    )
      return { ...turn, parts, state: event.type }
    return event.type === 'stopped'
      ? { ...turn, parts, state: 'cancelled' }
      : { ...turn, parts, state: 'failed', error: event.error }
  })
}

function replay({ entries, live }: Transcript): Turn[] {
  const turns = entries.reduce<Turn[]>(append, [])
  const at = entries.at(-1)?.at ?? 0
  return turns.map((turn) =>
    turn.role === 'assistant' && turn.state === 'running' && !live.includes(turn.id)
      ? { ...turn, parts: settle(turn.parts, at, true), state: 'cancelled' }
      : turn,
  )
}

// Listen before taking the snapshot. A session token identifies this opening,
// including a switch back to the same project or an earlier conversation.
let generation = 0
let loading: AgentUpdate[] | null = null
const pending = new Map<number, AgentUpdate>()

export function receiveAgent(update: AgentUpdate): void {
  if (loading) {
    loading.push(update)
    return
  }
  const state = useConversation.getState()
  if (update.session !== state.session || update.entry.seq <= state.through) return
  pending.set(update.entry.seq, update)
  let next = state
  while (pending.has(next.through + 1)) {
    const { entry, unsaved } = pending.get(next.through + 1)!
    pending.delete(entry.seq)
    const { event } = entry
    if (
      event.type !== 'event' ||
      event.event.type === 'tool_finished' ||
      event.event.type === 'revisited'
    )
      refreshAgentProgress()
    next = {
      ...next,
      turns: append(next.turns, entry),
      through: entry.seq,
      first: next.first ?? entry.seq,
      unsaved,
    }
    if (event.type === 'sent') {
      next.model = event.model
      next.chats = next.chats.map((chat) =>
        chat.id === next.id && !chat.title ? { ...chat, title: event.prompt.slice(0, 96) } : chat,
      )
    }
  }
  if (next !== state) useConversation.setState(next)
}

export function closeConversation(): void {
  sending = Promise.resolve()
  unacknowledged.clear()
  generation++
  loading = null
  pending.clear()
  useConversation.setState(useConversation.getInitialState())
}

/** A new chat, a history selection and a replacement message all change
 * the session. Buffer stream events until its initial snapshot arrives. */
export async function restoreConversation(
  select?: string | null | { edit: string; message: string; model: string },
): Promise<void> {
  const state = useConversation.getState()
  const edit = typeof select === 'object' && select !== null
  if (
    edit &&
    (state.loading ||
      state.submitting ||
      state.unsaved ||
      state.recovery === 'read_only' ||
      !state.session ||
      state.editing?.run !== select.edit)
  )
    return
  const active = ++generation
  loading = []
  useConversation.setState({ loading: true })
  try {
    let snapshot: Transcript | null
    if (select === undefined) snapshot = await commands.getAgentHistory(null, null)
    else if (typeof select === 'string' || select === null)
      snapshot = await commands.selectAgentChat(state.session!, select)
    else {
      const result = await commands.runAgent(state.session!, select.message, select.model, {
        edit: select.edit,
      })
      if (!result.edited) throw new Error(i18n.t('agent.historyError'))
      snapshot = result.edited
    }
    if (active !== generation) return
    if (!snapshot) {
      closeConversation()
      return
    }
    const { session, id, chats, entries, model, through, older } = snapshot
    const same = session === state.session
    const late = same ? [...pending.values()] : []
    pending.clear()
    useConversation.setState({
      ...useConversation.getInitialState(),
      session,
      id,
      model,
      chats,
      recovery: snapshot.recovery,
      turns: replay(snapshot),
      first: entries[0]?.seq ?? null,
      through,
      older,
      prompt: same || edit ? useConversation.getState().prompt : '',
      workflow: same || edit ? useConversation.getState().workflow : null,
      editing: same ? useConversation.getState().editing : null,
      submitting: same ? useConversation.getState().submitting : 0,
    })
    if (same) refreshAgentProgress()
    loading.push(...late)
  } catch (error) {
    if (active !== generation) return
    // A rejected edit did not switch chats. Retrying in place also keeps
    // messages loaded from older pages and their draft available.
    if (edit && state.editing) {
      useConversation.setState({ editing: { ...state.editing, error: String(error) } })
    } else {
      useConversation.setState({ unsaved: String(error) })
    }
  } finally {
    if (active === generation) {
      const buffered = loading
      loading = null
      useConversation.setState({ loading: false })
      buffered?.forEach(receiveAgent)
    }
  }
}

export async function loadEarlier(): Promise<void> {
  const { session, first, older } = useConversation.getState()
  if (!session || !first || !older) return
  const snapshot = await commands.getAgentHistory(session, first)
  if (!snapshot) return
  useConversation.setState((state) =>
    state.session === snapshot.session && state.first === first
      ? {
          turns: [...replay(snapshot), ...state.turns],
          first: snapshot.entries[0]?.seq ?? null,
          older: snapshot.older,
        }
      : state,
  )
}

// Serialize acceptance only. The desktop settles the preceding generation
// while the next request is already visible and can itself be stopped.
let sending = Promise.resolve()
const unacknowledged = new Set<{ session: string; stopped: boolean }>()

export function stopGeneration(session: string, run?: string) {
  for (const request of unacknowledged) {
    if (request.session === session) request.stopped = true
  }
  if (run)
    void commands.stopAgent(session, run).catch((error) => {
      if (useConversation.getState().session === session)
        useConversation.setState({ unsaved: String(error) })
    })
}

export function submitMessage(
  session: string,
  message: string,
  model: string,
  selection: Selection,
) {
  const request = { session, stopped: false }
  unacknowledged.add(request)
  const { workflow } = useConversation.getState()
  useConversation.setState((state) => ({
    submitting: state.submitting + 1,
    prompt: '',
    workflow: null,
  }))
  sending = sending.then(async () => {
    if (useConversation.getState().session !== session) return
    try {
      const { run } = await commands.runAgent(session, message, model, {
        message: { selection, workflow },
      })
      if (request.stopped) await commands.stopAgent(session, run)
    } catch (error) {
      useConversation.setState((state) =>
        state.session === session
          ? {
              prompt: [message, state.prompt].filter(Boolean).join('\n'),
              workflow: state.workflow ?? workflow,
              unsaved: String(error),
            }
          : state,
      )
    } finally {
      unacknowledged.delete(request)
      useConversation.setState((state) =>
        state.session === session ? { submitting: Math.max(0, state.submitting - 1) } : state,
      )
    }
  })
}
