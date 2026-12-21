import { QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AgentPanel } from '@/components/editor/AgentPanel'
import { closeConversation, receiveAgent, restoreConversation, useConversation } from '@/lib/agent'
import { modelsKey, preferencesKey, queryClient } from '@/lib/queries'
import { commands, type Entry, type Transcript } from '@koharu/ipc/protocol'

function snapshot(entries: Entry[] = []): Transcript {
  return {
    session: 'open',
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

const sent = entry(1, { type: 'sent', prompt: 'Translate the chapter', model: 'old/local' })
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
  beforeEach(closeConversation)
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
})
