import { QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AgentPanel } from '@/components/editor/AgentPanel'
import { closeConversation, receiveAgent, restoreConversation, useConversation } from '@/lib/agent'
import { modelsKey, preferencesKey, projectKey, queryClient } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import translations from '@/public/locales/en-US/translation.json'
import { commands, type AgentStart, type Entry, type Transcript } from '@koharu/ipc/protocol'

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
  workflow: null,
  selection,
  prompt: 'Translate the chapter',
  model: 'old/local',
})
const partial = entry(2, { type: 'event', event: { type: 'text', delta: 'An incomplete answer' } })

function show(model = 'new/local') {
  queryClient.setQueryData(modelsKey, [])
  queryClient.setQueryData(preferencesKey, { agent: { model, reasoning: null } })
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

  it('restores automatic retries in one turn without reissuing the request or reusing a draft tool', async () => {
    const send = vi.spyOn(commands, 'runAgent')
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(
      snapshot([
        sent,
        partial,
        entry(3, {
          type: 'event',
          event: { type: 'tool_input', tool: 'edit', part: 0, delta: '{' },
        }),
        entry(4, { type: 'event', event: { type: 'continuing', attempt: 1, limit: 4 } }),
        entry(5, {
          type: 'event',
          event: { type: 'tool_started', tool: 'edit', call: 1, arguments: {} },
        }),
        entry(6, {
          type: 'event',
          event: { type: 'tool_finished', tool: 'edit', call: 1, result: {}, error: null },
        }),
        entry(7, { type: 'output_limit' }),
      ]),
    )
    await restoreConversation()
    show()
    expect(useConversation.getState().turns).toMatchObject([
      { role: 'user' },
      {
        state: 'output_limit',
        parts: [
          { type: 'text' },
          { call: -1, state: 'cancelled' },
          { type: 'continuing' },
          { call: 1, state: 'done' },
        ],
      },
    ])
    expect(send).not.toHaveBeenCalled()
  })

  it('only formats a saved tool result when opened and reuses it during streaming', async () => {
    const readText = vi.fn(() => 'chapter contents')
    const result = {
      get text() {
        return readText()
      },
    }
    const restored = snapshot([
      sent,
      entry(2, {
        type: 'event',
        event: { type: 'tool_started', tool: 'get_texts', call: 1, arguments: {} },
      }),
      entry(3, {
        type: 'event',
        event: {
          type: 'tool_finished',
          tool: 'get_texts',
          call: 1,
          result,
          error: null,
        },
      }),
    ])
    restored.live = ['one']
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(restored)
    await restoreConversation()
    show()
    expect(readText).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: /get_texts/ }))
    const summary = await screen.findByText(translations.agent.result)
    expect(readText).not.toHaveBeenCalled()
    fireEvent.click(summary)
    expect(await screen.findByText(/chapter contents/)).toBeVisible()
    const renders = readText.mock.calls.length
    act(() =>
      receiveAgent({
        session: 'open',
        entry: entry(4, { type: 'event', event: { type: 'text', delta: 'Next paragraph' } }),
        unsaved: null,
      }),
    )
    expect(await screen.findByText('Next paragraph')).toBeInTheDocument()
    expect(readText).toHaveBeenCalledTimes(renders)
    fireEvent.click(summary)
    await waitFor(() => expect(screen.queryByText(/chapter contents/)).not.toBeInTheDocument())
  })

  it('inserts a preset alongside a draft without sending', async () => {
    const send = vi.spyOn(commands, 'runAgent')
    send.mockResolvedValue({ run: 'one', edited: null })
    useConversation.setState({ session: 'open', prompt: 'Please keep the names.' })
    show()
    fireEvent.click(screen.getByRole('button', { name: translations.agent.presets }))
    fireEvent.click(await screen.findByRole('button', { name: translations.agent.polish }))
    expect(screen.getByRole('textbox')).toHaveValue(
      'Please keep the names.\n\n' + translations.agent.prompts.polish,
    )
    expect(send).not.toHaveBeenCalled()
    const input = screen.getByRole('textbox')
    fireEvent.change(input, { target: { value: 'My edited prompt' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    await waitFor(() =>
      expect(send).toHaveBeenCalledWith('open', 'My edited prompt', 'new/local', {
        message: { selection: expect.anything(), workflow: { fluency: { direct_model: null } } },
      }),
    )
    expect(useConversation.getState().workflow).toBeNull()
  })

  it('keeps editorial decisions separate from pending translations and queues a stage change only on send', async () => {
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(
      snapshot([sent, entry(2, { type: 'review_paused' })]),
    )
    vi.mocked(commands.getAgentProgress).mockResolvedValue({
      total: 4,
      delivered: 3,
      reviewed: [[1, 2]],
      remaining: [[3, 4]],
      confirmed: ['b1'],
      deferred: ['b4'],
      changed: [],
      issues: {},
      editorial: {
        stage: 'editorial',
        direct_model: null,
        batch: [3, 4],
        decisions: [
          {
            page: 'p2',
            block: 'b2',
            question: 'Which title?',
            candidate: 'Captain',
            resolution: null,
          },
        ],
      },
    })
    const send = vi.spyOn(commands, 'runAgent').mockResolvedValue({ run: 'next', edited: null })
    await restoreConversation()
    show()
    expect(screen.getByText(translations.agent.reviewPaused)).toBeInTheDocument()
    fireEvent.click(await screen.findByRole('button', { name: /2\s*\/\s*4/ }))
    expect(await screen.findByText('Which title?')).toBeInTheDocument()
    expect(screen.getByText('b4')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: translations.agent.presets }))
    fireEvent.click(await screen.findByRole('button', { name: translations.agent.polish }))
    fireEvent.click(screen.getByRole('button', { name: translations.agent.fluency }))
    expect(useConversation.getState().workflow).toBeNull()
    expect(
      screen.getByRole('combobox', { name: translations.agent.reviewStage }),
    ).toHaveTextContent(translations.agent.editorial)
    fireEvent.change(screen.getByRole('textbox'), { target: { value: '' } })
    fireEvent.click(screen.getByRole('combobox', { name: translations.agent.reviewStage }))
    const option = await screen.findByRole('option', { name: translations.agent.reconciliation })
    fireEvent.pointerDown(option, { pointerType: 'mouse' })
    fireEvent.click(option)
    expect(screen.getByRole('textbox')).toHaveValue(translations.agent.resumeStage)
    expect(send).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: translations.agent.send }))
    await waitFor(() =>
      expect(send).toHaveBeenCalledWith('open', translations.agent.resumeStage, 'new/local', {
        message: {
          selection: expect.anything(),
          workflow: { resume: { stage: 'reconciliation', direct_model: null } },
        },
      }),
    )
  })

  it('inherits Agent reasoning and can turn it off for just this review without changing preferences', async () => {
    const model = 'lmstudio/alias'
    vi.spyOn(commands, 'listStudioModels').mockResolvedValue([
      {
        key: 'owner/model',
        name: 'Switchable',
        maximum: 65536,
        reasoning_switch: true,
        instances: [{ id: 'alias', context: 8192 }],
      },
    ])
    useKoharuStore.setState({ panel: 'agent' })
    useConversation.setState({ session: 'open' })
    show(model)
    await screen.findByText('Switchable')
    fireEvent.click(screen.getByRole('button', { name: translations.agent.presets }))
    fireEvent.click(await screen.findByRole('button', { name: translations.agent.polish }))
    expect(useConversation.getState().workflow).toEqual({ fluency: { direct_model: null } })
    const picker = screen.getByRole('combobox', { name: translations.agent.reasoning })
    expect(picker).toHaveTextContent(translations.agent.inheritReasoning)
    fireEvent.click(picker)
    const option = await screen.findByRole('option', { name: translations.agent.offForReview })
    fireEvent.pointerDown(option, { pointerType: 'mouse' })
    fireEvent.click(option)
    expect(useConversation.getState().workflow).toEqual({ fluency: { direct_model: model } })
    expect(queryClient.getQueryData(preferencesKey)).toMatchObject({
      agent: { model, reasoning: null },
    })
  })

  it('uses the loaded window and last call instead of accumulating usage or unloading by model key', async () => {
    const model = 'lmstudio/custom'
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue({
      ...snapshot([
        entry(1, { type: 'sent', workflow: null, prompt: 'Inspect', model, selection }),
        entry(2, { type: 'event', event: { type: 'context_used', tokens: 1024 } }),
        entry(3, { type: 'event', event: { type: 'context_used', tokens: 2048 } }),
        entry(4, { type: 'completed', answer: 'Done' }),
      ]),
      model,
    })
    vi.spyOn(commands, 'listStudioModels').mockResolvedValue([
      {
        key: 'owner/key',
        name: 'Test',
        maximum: 65536,
        reasoning_switch: true,
        instances: [
          { id: 'other', context: 65536 },
          { id: 'custom', context: 8192 },
        ],
      },
    ])
    const manage = vi.spyOn(commands, 'manageStudioModel').mockResolvedValue(null)
    await restoreConversation()
    useKoharuStore.setState({ panel: 'agent' })
    show(model)
    fireEvent.click(await screen.findByText('25%'))
    expect(screen.getByRole('button', { name: translations.agent.model })).toHaveTextContent('Test')
    expect(await screen.findByText(/2,048 \/ 8,192 \(25%\)/)).toBeVisible()
    expect(manage).not.toHaveBeenCalled()
    fireEvent.click((await screen.findAllByRole('button', { name: translations.agent.unload }))[1])
    await waitFor(() => expect(manage).toHaveBeenCalledWith({ kind: 'unload', instance: 'custom' }))
  })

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

  it('edits only the selected user message and keeps a separate composer draft on cancel', async () => {
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(
      snapshot([sent, partial, entry(3, { type: 'stopped' })]),
    )
    const send = vi.spyOn(commands, 'runAgent')
    await restoreConversation()
    show()
    const input = screen.getByRole('textbox', { name: translations.agent.message })
    fireEvent.change(input, { target: { value: 'another thought' } })
    fireEvent.click(screen.getByRole('button', { name: translations.agent.editMessage }))
    const edit = screen.getByRole('textbox', { name: translations.agent.editMessage })
    expect(edit).toHaveValue('Translate the chapter')
    expect(edit).toHaveFocus()
    expect(screen.getByRole('button', { name: translations.agent.saveAndSend })).toBeDisabled()
    fireEvent.change(edit, { target: { value: '  ' } })
    fireEvent.keyDown(edit, { key: 'Enter' })
    fireEvent.change(edit, { target: { value: 'Only page 9' } })
    fireEvent.keyDown(edit, { key: 'Enter', isComposing: true })
    fireEvent.keyDown(edit, { key: 'Enter', shiftKey: true })
    fireEvent.keyDown(edit, { key: 'Escape' })
    expect(send).not.toHaveBeenCalled()
    expect(input).toHaveValue('another thought')
    expect(input).toBeEnabled()
    expect(screen.getByText('Translate the chapter')).toBeInTheDocument()
    expect(screen.getByText('An incomplete answer')).toBeInTheDocument()
  })

  it('replaces a running turn, buffers early replies and drops trailing events from the original', async () => {
    const old = snapshot([sent, partial])
    old.live = ['one']
    vi.spyOn(commands, 'getAgentHistory').mockResolvedValue(old)
    const accepted = Promise.withResolvers<AgentStart>()
    const send = vi.spyOn(commands, 'runAgent').mockReturnValue(accepted.promise)
    await restoreConversation()
    useConversation.setState({ prompt: 'later' })
    show()
    fireEvent.click(screen.getByRole('button', { name: translations.agent.editMessage }))
    expect(send).not.toHaveBeenCalled()
    const input = screen.getByRole('textbox', { name: translations.agent.editMessage })
    fireEvent.change(input, { target: { value: 'Just check names' } })
    fireEvent.click(screen.getByRole('button', { name: translations.agent.stopAndSend }))
    expect(send).toHaveBeenCalledWith('open', 'Just check names', 'new/local', { edit: 'one' })
    const edited = {
      ...snapshot([
        entry(
          1,
          {
            type: 'sent',
            workflow: null,
            selection,
            model: 'new/local',
            prompt: 'Just check names',
          },
          'replacement',
        ),
      ]),
      id: 'branch',
      session: 'new',
      model: 'new/local',
      live: ['replacement'],
    }
    act(() => {
      receiveAgent({ session: 'open', entry: entry(3, { type: 'stopped' }), unsaved: null })
      receiveAgent({
        session: 'new',
        entry: entry(
          2,
          { type: 'event', event: { type: 'text', delta: 'New reply' } },
          'replacement',
        ),
        unsaved: null,
      })
      accepted.resolve({ run: 'replacement', edited })
    })
    expect(await screen.findByText('New reply')).toBeInTheDocument()
    expect(screen.queryByText('An incomplete answer')).not.toBeInTheDocument()
    expect(screen.getByRole('textbox')).toHaveValue('later')
    expect(useConversation.getState()).toMatchObject({
      id: 'branch',
      session: 'new',
      editing: null,
      through: 2,
      turns: [{ text: 'Just check names' }, { state: 'running' }],
    })
    expect(send).toHaveBeenCalledTimes(1)
  })

  it('retries a failed edit on an earlier page without losing the draft or reloading history', async () => {
    const history = vi
      .spyOn(commands, 'getAgentHistory')
      .mockResolvedValueOnce({
        ...snapshot([entry(3, sent.event, 'later')]),
        through: 3,
        older: true,
      })
      .mockResolvedValueOnce(snapshot([sent, partial]))
    const send = vi
      .spyOn(commands, 'runAgent')
      .mockRejectedValueOnce('disk full')
      .mockResolvedValueOnce({
        run: 'replacement',
        edited: {
          ...snapshot([
            entry(
              1,
              { type: 'sent', workflow: null, selection, prompt: 'Retry this', model: 'new/local' },
              'replacement',
            ),
          ]),
          id: 'branch',
          session: 'new',
          live: ['replacement'],
        },
      })
    await restoreConversation()
    show()
    fireEvent.click(screen.getByRole('button', { name: translations.agent.earlier }))
    await screen.findByText('An incomplete answer')
    fireEvent.click(screen.getAllByRole('button', { name: translations.agent.editMessage })[0]!)
    const edit = screen.getByRole('textbox', { name: translations.agent.editMessage })
    fireEvent.change(edit, { target: { value: 'Retry this' } })
    fireEvent.keyDown(edit, { key: 'Enter' })
    expect(await screen.findByRole('alert')).toHaveTextContent('disk full')
    expect(edit).toHaveValue('Retry this')
    expect(screen.getByText('An incomplete answer')).toBeInTheDocument()
    expect(useConversation.getState().session).toBe('open')
    fireEvent.click(screen.getByRole('button', { name: translations.agent.saveAndSend }))
    await waitFor(() => expect(useConversation.getState().session).toBe('new'))
    expect(send).toHaveBeenLastCalledWith('open', 'Retry this', 'new/local', { edit: 'one' })
    expect(history).toHaveBeenCalledTimes(2)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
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
    expect(
      screen.queryByRole('button', { name: translations.agent.editMessage }),
    ).not.toBeInTheDocument()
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
      editorial: null,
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
    const first = Promise.withResolvers<AgentStart>()
    const send = vi
      .spyOn(commands, 'runAgent')
      .mockReturnValueOnce(first.promise)
      .mockResolvedValue({ run: 'two', edited: null })
    const stop = vi.spyOn(commands, 'stopAgent').mockResolvedValue(null)
    await restoreConversation()
    show()
    const input = screen.getByRole('textbox', { name: 'Message Koharu Agent' })
    fireEvent.change(input, { target: { value: 'Translate the chapter' } })
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true })
    expect(input).toHaveValue('Translate the chapter')
    fireEvent.keyDown(input, { key: 'Enter' })
    await waitFor(() => expect(send).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole('button', { name: translations.activity.stop }))
    queryClient.setQueryData(projectKey, { page: 'p12' })
    useKoharuStore.setState({ selectedLayers: selection.layers, selectedPages: selection.pages })
    fireEvent.change(input, { target: { value: 'Keep the names' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
    queryClient.setQueryData(projectKey, { page: 'p18' })
    useKoharuStore.setState({ selectedLayers: [], selectedPages: ['p18'] })
    first.resolve({ run: 'one', edited: null })
    await waitFor(() => expect(stop).toHaveBeenCalledWith('open', 'one'))
    await waitFor(() =>
      expect(send).toHaveBeenLastCalledWith('open', 'Keep the names', 'new/local', {
        message: { selection, workflow: null },
      }),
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
      { type: 'sent', workflow: null, selection, prompt: 'Keep the names', model: 'new/local' },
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
    fireEvent.click(screen.getByRole('button', { name: translations.activity.stop }))
    expect(stop).toHaveBeenLastCalledWith('open', 'two')
  })
})
