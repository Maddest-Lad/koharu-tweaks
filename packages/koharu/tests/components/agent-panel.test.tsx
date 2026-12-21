import { QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AgentPanel } from '@/components/editor/AgentPanel'
import { closeConversation, receiveAgent, restoreConversation, useConversation } from '@/lib/agent'
import { modelsKey, preferencesKey, projectKey, queryClient } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { commands, type Entry, type Transcript } from '@koharu/ipc/protocol'

function snapshot(entries: Entry[] = []): Transcript {
  return {
    session: 'open',
    recovery: null,
    id: 'chat',
    model: 'old/local',
    live: [],
    older: false,
    chats: [{ id: 'chat', title: 'Translate the chapter', moved: null }],
    entries,
    through: entries.length,
  }
}

function entry(seq: number, event: Entry['event'], run = 'one'): Entry {
  return { seq, run, event, at: seq * 1000 }
}

const selection = { page: 'p12', pages: ['p12'], layers: ['a', 'b', 'c'] }
const sent = entry(1, {
  type: 'sent',
  selection,
  prompt: 'Translate the chapter',
  model: 'old/local',
})
const partial = entry(2, { type: 'event', event: { type: 'text', delta: 'An incomplete answer' } })

function show() {
  queryClient.setQueryData(modelsKey, [])
  queryClient.setQueryData(preferencesKey, { agent: { model: 'new/local', reasoning: null } })
  return render(
    <QueryClientProvider client={queryClient}>
      <AgentPanel />
    </QueryClientProvider>,
  )
}

describe('Agent panel', () => {
  beforeEach(() => {
    closeConversation()
    vi.spyOn(commands, 'getAgentProgress').mockResolvedValue(null)
  })
  afterEach(() => vi.restoreAllMocks())

  it('restores partial text offline and leaves the old chat intact if New Chat fails', async () => {
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(snapshot([sent, partial]))
    vi.spyOn(commands, 'selectAgentChat').mockRejectedValue('disk full')
    const send = vi.spyOn(commands, 'runAgent')
    await restoreConversation()
    show()
    expect(screen.getByText('An incomplete answer')).toBeInTheDocument()
    expect(screen.getByText(/old\/local.*new\/local/)).toBeInTheDocument()
    expect(useConversation.getState().turns[1]).toMatchObject({ state: 'cancelled' })
    fireEvent.click(screen.getByRole('button', { name: 'New chat' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('disk full')
    expect(screen.getByText('Translate the chapter')).toBeInTheDocument()
    expect(send).not.toHaveBeenCalled()
  })

  it('merges a late snapshot with live events by sequence and rejects events from other chats', async () => {
    const state = snapshot([sent])
    state.live = ['one']
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(state)
    const loading = restoreConversation()
    const failed = entry(3, { type: 'failed', error: 'finish_reason=Length' })
    for (const item of [failed, sent, partial, partial]) {
      receiveAgent({ session: 'open', entry: item, unsaved: null })
    }
    await loading
    show()
    expect(screen.getAllByText('An incomplete answer')).toHaveLength(1)
    expect(screen.getByText('finish_reason=Length')).toBeInTheDocument()
    vi.spyOn(commands, 'selectAgentChat').mockResolvedValue({
      ...snapshot(),
      session: 'other',
      id: 'other',
      model: null,
    })
    await act(() => restoreConversation(null))
    receiveAgent({ session: 'open', entry: sent, unsaved: null })
    expect(useConversation.getState().turns).toEqual([])
  })

  it('keeps readable content when the saved task is damaged and allows a separate chat', async () => {
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue({
      ...snapshot([sent, partial, entry(3, { type: 'damaged' })]),
      recovery: 'read_only',
    })
    vi.spyOn(commands, 'selectAgentChat').mockResolvedValue({
      ...snapshot(),
      id: 'fresh',
      session: 'fresh',
    })
    await restoreConversation()
    show()
    expect(screen.getByText('An incomplete answer')).toBeInTheDocument()
    expect(screen.getByRole('textbox')).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'New chat' }))
    await waitFor(() => expect(screen.getByRole('textbox')).toBeEnabled())
    expect(useConversation.getState().id).toBe('fresh')
  })

  it('shows revalidated ranges for the current chat and drops stale progress on New Chat', async () => {
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(
      snapshot([sent, partial, entry(3, { type: 'repetition' })]),
    )
    vi.mocked(commands.getAgentProgress).mockResolvedValueOnce({
      total: 60,
      delivered: 59,
      reviewed: [
        [1, 7],
        [9, 15],
      ],
      remaining: [
        [8, 8],
        [16, 60],
      ],
      confirmed: ['b1', 'b4'],
      changed: ['p8'],
      issues: {},
      deferred: ['b19'],
    })
    await restoreConversation()
    show()
    const progress = await screen.findByRole('button', { name: /14\s*\/\s*60/ })
    fireEvent.click(progress)
    expect(await screen.findByText('1–7, 9–15')).toBeInTheDocument()
    expect(screen.getByText('8, 16–60')).toBeInTheDocument()
    expect(screen.getByText('b1, b4')).toBeInTheDocument()
    expect(useConversation.getState().turns[1]).toMatchObject({ state: 'repetition' })
    vi.spyOn(commands, 'selectAgentChat').mockResolvedValue({
      ...snapshot(),
      id: 'second',
      session: 'second',
    })
    await act(() => restoreConversation(null))
    expect(screen.queryByText('1–7, 9–15')).not.toBeInTheDocument()
  })

  it('remembers Stop before acknowledgement and keeps a correction active past late tool receipts', async () => {
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(snapshot())
    const first = Promise.withResolvers<string>()
    const send = vi
      .spyOn(commands, 'runAgent')
      .mockReturnValueOnce(first.promise)
      .mockResolvedValue('two')
    const stop = vi.spyOn(commands, 'stopAgent').mockResolvedValue(null)
    await restoreConversation()
    show()
    const input = screen.getByRole('textbox', { name: 'Message Koharu Agent' })
    fireEvent.change(input, { target: { value: 'Translate the chapter' } })
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true })
    expect(input).toHaveValue('Translate the chapter')
    fireEvent.keyDown(input, { key: 'Enter' })
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    queryClient.setQueryData(projectKey, { page: 'p12' })
    useKoharuStore.setState({ selectedLayers: selection.layers, selectedPages: selection.pages })
    fireEvent.change(input, { target: { value: 'Keep the names' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
    queryClient.setQueryData(projectKey, { page: 'p18' })
    useKoharuStore.setState({ selectedLayers: [], selectedPages: ['p18'] })
    first.resolve('one')
    await waitFor(() => expect(stop).toHaveBeenCalledWith('open', 'one'))
    await waitFor(() =>
      expect(send).toHaveBeenLastCalledWith('open', 'Keep the names', 'new/local', selection),
    )
    const started = (call: number) =>
      entry(call + 1, {
        type: 'event',
        event: { type: 'tool_started', tool: 'edit', call, arguments: { call } },
      })
    const finished = (seq: number, call: number) =>
      entry(seq, {
        type: 'event',
        event: {
          type: 'tool_finished',
          tool: 'edit',
          call,
          result: { changed: call },
          error: null,
        },
      })
    const redirect = entry(
      4,
      { type: 'sent', selection, prompt: 'Keep the names', model: 'new/local' },
      'two',
    )
    act(() => {
      for (const item of [
        sent,
        started(1),
        started(2),
        redirect,
        finished(5, 2),
        finished(6, 1),
        entry(7, { type: 'stopped' }),
      ]) {
        receiveAgent({ session: 'open', entry: item, unsaved: null })
      }
    })
    const { turns } = useConversation.getState()
    expect(turns[1]).toMatchObject({
      state: 'cancelled',
      parts: [
        { call: 1, result: { changed: 1 } },
        { call: 2, result: { changed: 2 } },
      ],
    })
    expect(turns[3]).toMatchObject({ state: 'running', id: 'two' })
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(stop).toHaveBeenLastCalledWith('open', 'two')
  })
})
