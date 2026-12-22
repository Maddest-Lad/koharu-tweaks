'use client'

import { useIsMutating, useMutation } from '@tanstack/react-query'
import {
  ArrowUp,
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  History,
  Pencil,
  Square,
  SquarePen,
  X,
} from 'lucide-react'
import { memo, useEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { Markdown } from '@/components/controls/Markdown'
import { ModelPicker } from '@/components/controls/ModelPicker'
import {
  loadEarlier,
  restoreConversation,
  stopGeneration,
  submitMessage,
  useAgentProgress,
  useConversation,
  type Part,
  type Turn,
} from '@/lib/agent'
import { modelName, REASONING, vendorOf } from '@/lib/models'
import { agentSelection, useModels, usePreferences, useSavePreferences } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { type AgentConfig, type ReviewProgress, type ReviewStage } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@koharu/ui/components/collapsible'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { Spinner } from '@koharu/ui/components/spinner'
import { Textarea } from '@koharu/ui/components/textarea'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'
import { cn } from '@koharu/ui/lib/utils'

import { AgentPresets, StudioControls, studioActionKey, useStudioModel } from './AgentControls'

/** The in-app agent's conversation about the open project, as Claude Desktop and Codex lay a chat
 * out: the user's messages in bubbles, the agent's replies as plain text with its thinking and
 * tool calls folded beside them, and a composer holding the model, its reasoning, and New chat. */
export function AgentPanel() {
  const { t } = useTranslation()
  const {
    turns,
    editing,
    prompt,
    workflow,
    session,
    chats,
    id,
    older,
    loading,
    submitting,
    unsaved,
    recovery,
    model: previousModel,
  } = useConversation()
  const changingModel = useIsMutating({ mutationKey: studioActionKey }) > 0
  const progress = useAgentProgress(session).data
  const stage = progress?.editorial?.stage
  const [history, setHistory] = useState(false)
  const shown = useKoharuStore((state) => state.panel === 'agent')
  const [choosing, setChoosing] = useState(false)
  const running = turns.findLast(
    (turn) => turn.role === 'assistant' && turn.state === 'running',
  )?.id
  const busy = !!running || submitting > 0
  const models = (useModels().data ?? []).filter((model) => model.tools)
  const preferences = usePreferences().data
  const model = preferences?.agent.model ?? null
  const studio = !!model && vendorOf(model) === 'lmstudio'
  const studioInfo = useStudioModel(studio && shown ? model : null, busy || changingModel)
  const selectedName = studioInfo.model?.name ?? modelName(models, model)
  const save = useSavePreferences()
  const list = useRef<HTMLDivElement>(null)
  const editor = useRef<HTMLTextAreaElement>(null)
  const editRun = editing?.run
  useEffect(() => {
    const input = editor.current
    if (input && editRun) {
      input.focus({ preventScroll: true })
      input.parentElement?.scrollIntoView({ block: 'nearest' })
    }
  }, [editRun])
  // Whether the transcript follows what arrives: until the user scrolls up from its end.
  const following = useRef(true)
  const earlier = useMutation({ mutationFn: loadEarlier })

  // Hidden behind another tab it has nowhere to scroll, so it catches up once shown.
  useEffect(() => {
    const viewport = list.current
    if (viewport && !editRun && following.current) viewport.scrollTop = viewport.scrollHeight
  }, [turns, shown, editRun])

  // Progress details and the composer resize independently of the message list.
  useEffect(() => {
    const viewport = list.current
    if (!viewport) return
    const resize = new ResizeObserver(() => {
      if (!editRun && following.current) viewport.scrollTop = viewport.scrollHeight
    })
    resize.observe(viewport)
    return () => resize.disconnect()
  }, [preferences, shown, editRun])

  if (!preferences) {
    return (
      <div className='grid min-h-0 flex-1 place-items-center p-6 text-[11px] text-muted-foreground'>
        {t('agent.loading')}
      </div>
    )
  }

  const config = preferences.agent
  const starting =
    workflow && typeof workflow === 'object' && 'fluency' in workflow ? workflow.fluency : null
  const resume =
    workflow && typeof workflow === 'object' && 'resume' in workflow ? workflow.resume : null
  const review = starting ?? resume ?? (workflow === 'general' ? null : progress?.editorial)
  const direct = review?.direct_model ?? null
  const switchable = !!studioInfo.model?.reasoning_switch
  const localChoice =
    !!model && !!review && (direct === model || (switchable && config.reasoning !== 'off'))
  const canSend =
    !!model &&
    !!session &&
    !loading &&
    !unsaved &&
    recovery !== 'read_only' &&
    !(studio && changingModel)
  const canEdit = !!session && !loading && !submitting && !unsaved && recovery !== 'read_only'
  const usage = turns.findLast((turn) => turn.role === 'assistant' && turn.tokens !== undefined)
  const picker =
    'h-6 w-auto min-w-0 gap-1 border-0 bg-transparent px-1.5 text-[11px] text-muted-foreground shadow-none hover:bg-muted hover:text-foreground dark:bg-transparent dark:hover:bg-muted'

  return (
    <div className='flex min-h-0 flex-1 flex-col'>
      <ScrollArea
        className='min-h-0 flex-1'
        viewportRef={list}
        viewportClassName='px-3 pt-3'
        onScrollCapture={() => {
          const viewport = list.current
          if (viewport) {
            following.current =
              viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 40
          }
        }}
      >
        {turns.length ? (
          <div className='grid min-w-0 gap-4 pb-3'>
            {older && (
              <Button
                size='sm'
                variant='ghost'
                disabled={earlier.isPending}
                onClick={() => {
                  following.current = false
                  earlier.mutate()
                }}
              >
                {t('agent.earlier')}
              </Button>
            )}
            {turns.map((turn) =>
              turn.role === 'user' ? (
                editing?.run === turn.run ? (
                  <div
                    key={turn.id}
                    className='grid min-w-0 gap-2 rounded-xl border border-input bg-muted/50 p-2'
                  >
                    <Textarea
                      ref={editor}
                      aria-label={t('agent.editMessage')}
                      value={editing.text}
                      readOnly={loading}
                      className='max-h-52 resize-none bg-background text-xs leading-5'
                      onChange={(e) =>
                        useConversation.setState({
                          editing: { run: turn.run, text: e.target.value },
                        })
                      }
                      onKeyDown={(event) => {
                        if (event.nativeEvent.isComposing) return
                        if (event.key === 'Escape') {
                          event.preventDefault()
                          event.stopPropagation()
                          cancelEdit()
                        } else if (event.key === 'Enter' && !event.shiftKey) {
                          event.preventDefault()
                          saveEdit(turn.text)
                        }
                      }}
                    />
                    {editing.error && (
                      <p role='alert' className='px-1 text-[11px] wrap-anywhere text-destructive'>
                        {editing.error}
                      </p>
                    )}
                    <p className='px-1 text-[11px] leading-4 text-muted-foreground'>
                      {t('agent.editHint')}
                    </p>
                    <div className='flex flex-wrap justify-end gap-1.5'>
                      <Button variant='ghost' size='sm' disabled={loading} onClick={cancelEdit}>
                        {t('agent.cancel')}
                      </Button>
                      <Button
                        size='sm'
                        disabled={!canSaveEdit(turn.text)}
                        onClick={() => saveEdit(turn.text)}
                      >
                        {loading ? (
                          <Spinner className='size-3.5' />
                        ) : (
                          <ArrowUp className='size-3.5' />
                        )}
                        {t(running ? 'agent.stopAndSend' : 'agent.saveAndSend')}
                      </Button>
                    </div>
                  </div>
                ) : (
                  <div key={turn.id} className='flex min-w-0 items-start justify-end gap-1'>
                    {!editing && recovery !== 'read_only' && (
                      <Button
                        type='button'
                        variant='ghost'
                        size='icon-sm'
                        disabled={!canEdit}
                        title={t('agent.editMessage')}
                        aria-label={t('agent.editMessage')}
                        className='mt-0.5 size-7 shrink-0 rounded-full text-muted-foreground hover:text-foreground'
                        onClick={() =>
                          useConversation.setState({ editing: { run: turn.run, text: turn.text } })
                        }
                      >
                        <Pencil className='size-3.5' />
                      </Button>
                    )}
                    <div className='max-w-[85%] min-w-0 rounded-2xl bg-muted px-3 py-2 text-xs leading-5 wrap-anywhere whitespace-pre-wrap select-text'>
                      {turn.text}
                    </div>
                  </div>
                )
              ) : (
                <AssistantTurn key={turn.id} turn={turn} />
              ),
            )}
          </div>
        ) : (
          <div className='grid min-h-72 place-items-center px-6 text-center'>
            <div>
              <Bot className='mx-auto size-6 text-primary' />
              <h3 className='mt-3 text-sm font-semibold'>{t('agent.emptyTitle')}</h3>
              <p className='mx-auto mt-1.5 max-w-60 text-[11px] leading-4 text-muted-foreground'>
                {t('agent.emptyDescription')}
              </p>
            </div>
          </div>
        )}
      </ScrollArea>

      <div className='shrink-0 p-2.5'>
        {progress && <Progress progress={progress} />}
        {recovery && (
          <p role='status' className='mb-2 text-[11px] leading-4 text-muted-foreground'>
            {t(recovery === 'read_only' ? 'agent.readOnly' : 'agent.rebuilt')}
          </p>
        )}
        {unsaved && (
          <div role='alert' className='mb-2 text-[11px] text-destructive'>
            <p className='wrap-anywhere'>
              {t('agent.historyError')} {unsaved}
            </p>
            <Button
              size='sm'
              variant='ghost'
              disabled={loading}
              onClick={() => void restoreConversation()}
            >
              {t('agent.retry')}
            </Button>
          </div>
        )}
        {model && previousModel && model !== previousModel && (
          <p className='mb-2 text-[11px] wrap-anywhere text-muted-foreground'>
            {t('agent.providerChange', { model: previousModel, next: model })}
          </p>
        )}
        <div className='rounded-2xl border border-input bg-background p-2 shadow-xs transition-colors focus-within:border-ring'>
          {(starting || stage) && (
            <div className='mb-1 flex min-w-0 items-center justify-between gap-2 border-b px-1 pb-1 text-[11px]'>
              <span className='truncate text-muted-foreground'>
                {t(workflow ? 'agent.onSend' : 'agent.reviewStage')}
              </span>
              {starting ? (
                <Button
                  type='button'
                  size='sm'
                  variant='ghost'
                  className='h-6 min-w-0 text-[11px]'
                  disabled={!!editing}
                  onClick={() => useConversation.setState({ workflow: null })}
                >
                  <span className='truncate'>{t('agent.fluency')}</span>
                  <X className='size-3 shrink-0' />
                </Button>
              ) : (
                <Choice<ReviewStage | 'general'>
                  size='sm'
                  side='top'
                  label={t('agent.reviewStage')}
                  value={workflow === 'general' ? workflow : (resume?.stage ?? stage ?? '')}
                  choices={{
                    editorial: t('agent.editorial'),
                    reconciliation: t('agent.reconciliation'),
                    final: t('agent.final'),
                    general: t('agent.general'),
                  }}
                  className={cn(picker, 'max-w-[68%]')}
                  disabled={!!editing || recovery === 'read_only'}
                  onChange={(next) => {
                    const current = progress?.editorial?.direct_model ?? null
                    const override = resume ? resume.direct_model : current
                    useConversation.setState({
                      workflow:
                        next === 'general'
                          ? next
                          : next === stage && override === current
                            ? null
                            : {
                                resume: {
                                  stage: next === stage ? null : next,
                                  direct_model: override,
                                },
                              },
                      prompt: !prompt && next !== 'general' ? t('agent.resumeStage') : prompt,
                    })
                  }}
                />
              )}
            </div>
          )}
          <div className='mb-1 flex min-w-0 items-center justify-between gap-1'>
            <AgentPresets disabled={!!editing || recovery === 'read_only'} />
            {studio && shown && (
              <StudioControls
                key={model}
                data={studioInfo}
                busy={busy || changingModel}
                tokens={usage?.role === 'assistant' && usage.model === model ? usage.tokens : null}
              />
            )}
          </div>
          <Textarea
            id='agent-message'
            value={prompt}
            disabled={!!editing || recovery === 'read_only'}
            aria-label={t('agent.message')}
            placeholder={t('agent.placeholder')}
            className='max-h-40 min-h-10 resize-none border-0 bg-transparent px-1 py-0.5 text-xs leading-5 shadow-none focus-visible:ring-0 dark:bg-transparent'
            onChange={(event) =>
              useConversation.setState({
                prompt: event.target.value,
                workflow: event.target.value.trim() ? workflow : null,
              })
            }
            onKeyDown={(event) => {
              if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return
              event.preventDefault()
              void submit()
            }}
          />
          <div className='grid min-w-0 grid-cols-[repeat(2,minmax(0,max-content))_1fr] items-center gap-0.5 pt-1'>
            <Popover open={choosing} onOpenChange={setChoosing}>
              <PopoverTrigger
                type='button'
                aria-label={t('agent.model')}
                title={selectedName || undefined}
                className={cn(
                  'flex items-center rounded-md outline-none focus-visible:ring-2 focus-visible:ring-ring/40 data-open:bg-muted data-open:text-foreground',
                  picker,
                )}
              >
                <span className='truncate'>{selectedName || t('inference.noModel')}</span>
                <ChevronDown className='size-3.5 shrink-0' />
              </PopoverTrigger>
              <PopoverContent
                side='top'
                align='start'
                sideOffset={6}
                className='w-(--anchor-width) min-w-64 gap-0 overflow-hidden p-1'
              >
                <ModelPicker
                  value={model}
                  models={models}
                  onSelect={(next) => {
                    setChoosing(false)
                    saveConfig({ ...config, model: next })
                  }}
                />
              </PopoverContent>
            </Popover>
            <Choice
              size='sm'
              side='top'
              value={
                localChoice
                  ? direct === model
                    ? 'direct'
                    : 'inherit'
                  : (config.reasoning ?? 'default')
              }
              disabled={localChoice && !!editing}
              choices={
                localChoice
                  ? { direct: t('agent.offForReview'), inherit: t('agent.inheritReasoning') }
                  : Object.fromEntries([
                      ['default', t('inference.providerDefault')],
                      ...REASONING.map((level) => [level, t(`reasoning.${level}`)]),
                    ])
              }
              label={t('agent.reasoning')}
              className={cn(
                picker,
                '*:data-[slot=select-value]:block *:data-[slot=select-value]:truncate',
              )}
              onChange={(reasoning) => {
                if (!localChoice) {
                  saveConfig({ ...config, reasoning: reasoning === 'default' ? null : reasoning })
                  return
                }
                const direct_model = reasoning === 'direct' ? model : null
                useConversation.setState({
                  workflow: starting
                    ? { fluency: { direct_model } }
                    : { resume: { stage: resume?.stage ?? null, direct_model } },
                })
              }}
            />
            <div className='ml-auto flex items-center gap-1'>
              <Popover open={history} onOpenChange={setHistory}>
                <PopoverTrigger
                  type='button'
                  aria-label={t('agent.history')}
                  disabled={!!editing || busy || loading || !session}
                  className='grid size-7 place-items-center rounded-full text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-50'
                >
                  <History className='size-3.5' />
                </PopoverTrigger>
                <PopoverContent side='top' align='end' sideOffset={6} className='w-64 gap-0 p-1'>
                  <ScrollArea className='max-h-64'>
                    {chats.map((chat) => (
                      <Button
                        key={chat.id}
                        variant='ghost'
                        size='sm'
                        disabled={id === chat.id}
                        title={chat.title ?? t('agent.newChat')}
                        className='h-auto min-h-8 w-full justify-start gap-1.5 overflow-hidden py-1.5 text-left'
                        onClick={() => select(chat.id)}
                      >
                        <div className='min-w-0 flex-1'>
                          <p className='truncate text-xs'>{chat.title ?? t('agent.newChat')}</p>
                          {chat.moved && (
                            <p
                              title={chat.moved}
                              className='truncate text-[10px] text-muted-foreground'
                            >
                              {t('agent.moved')} · {chat.moved}
                            </p>
                          )}
                        </div>
                        {chat.id === id && <Check className='size-3.5 shrink-0' />}
                      </Button>
                    ))}
                  </ScrollArea>
                </PopoverContent>
              </Popover>
              <Tooltip>
                <TooltipTrigger
                  render={
                    <Button
                      type='button'
                      variant='ghost'
                      size='icon-sm'
                      aria-label={t('agent.newChat')}
                      disabled={!!editing || busy || !session || loading || turns.length === 0}
                      className='size-7 rounded-full text-muted-foreground hover:text-foreground'
                      onClick={() => select(null)}
                    />
                  }
                >
                  <SquarePen className='size-3.5' />
                </TooltipTrigger>
                <TooltipContent side='top'>{t('agent.newChat')}</TooltipContent>
              </Tooltip>
              {busy && (
                <Button
                  type='button'
                  size='icon-sm'
                  aria-label={t('activity.stop')}
                  className='size-7 rounded-full'
                  onClick={() => session && stopGeneration(session, running)}
                >
                  <Square className='size-3 fill-current' />
                </Button>
              )}
              {!editing && (!busy || prompt.trim()) && (
                <Button
                  type='button'
                  size='icon-sm'
                  aria-label={t('agent.send')}
                  disabled={!canSend || !prompt.trim()}
                  className='size-7 rounded-full'
                  onClick={() => void submit()}
                >
                  <ArrowUp className='size-4' />
                </Button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )

  function saveConfig(agent: AgentConfig) {
    if (preferences) save.mutate({ ...preferences, agent })
  }

  function select(id: string | null) {
    setHistory(false)
    following.current = true
    void restoreConversation(id)
  }

  function cancelEdit() {
    if (!loading) useConversation.setState({ editing: null })
  }

  function canSaveEdit(original: string) {
    const message = editing?.text.trim()
    return canSend && canEdit && !!message && message !== original.trim()
  }

  function saveEdit(original: string) {
    if (!editing || !model || !canSaveEdit(original)) return
    following.current = true
    void restoreConversation({ edit: editing.run, message: editing.text.trim(), model })
  }

  function submit() {
    const message = prompt.trim()
    if (editing || !canSend || !message || !model || !session) return
    following.current = true
    submitMessage(session, message, model, agentSelection())
  }
}

function Progress({ progress }: { progress: ReviewProgress }) {
  const { t } = useTranslation()
  const { total, delivered, reviewed, remaining, confirmed, deferred, issues, changed } = progress
  const decisions = progress.editorial?.decisions ?? []
  const open = decisions.filter((q) => !q.resolution || q.resolution === 'needs_review')
  const count = reviewed.reduce((sum, [from, to]) => sum + to - from + 1, 0)
  const ranges = (pages: ReviewProgress['reviewed']) =>
    pages.map(([from, to]) => (from === to ? String(from) : `${from}–${to}`)).join(', ')
  const details = [
    [t('agent.reviewBatch'), progress.editorial?.batch && ranges([progress.editorial.batch])],
    [t('agent.reviewed'), ranges(reviewed)],
    [t('agent.remaining'), ranges(remaining)],
    [t('agent.confirmed'), confirmed.join(', ')],
    [t('agent.deferred'), deferred.join(', ')],
    [t('agent.changed'), changed.join(', ')],
    [t('agent.issues'), Object.keys(issues).join(', ')],
  ]
  return (
    <Collapsible className='mb-2 text-[11px] leading-4 text-muted-foreground'>
      <CollapsibleTrigger className='group flex w-full items-center gap-2 rounded-sm px-1 py-0.5 text-start outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring/40'>
        <span className='grid min-w-0 flex-1 gap-1'>
          <span className='flex flex-wrap justify-between gap-x-2 tabular-nums'>
            <span className='font-medium text-foreground'>
              {t('agent.reviewed')} {count}/{total}
            </span>
            <span>
              {t('agent.delivered')} {delivered} · {t('agent.confirmed')} {confirmed.length}
            </span>
          </span>
          <span className='h-1 overflow-hidden rounded-full bg-muted-foreground/15'>
            <span
              className='block h-full rounded-full bg-primary'
              style={{ width: `${total ? (count / total) * 100 : 0}%` }}
            />
          </span>
          {(open.length > 0 ||
            deferred.length > 0 ||
            changed.length > 0 ||
            Object.keys(issues).length > 0) && (
            <span className='flex flex-wrap gap-x-3'>
              {open.length > 0 && (
                <span>
                  {t('agent.questions')} {open.length}
                </span>
              )}
              {deferred.length > 0 && (
                <span>
                  {t('agent.deferred')} {deferred.length}
                </span>
              )}
              {changed.length > 0 && (
                <span>
                  {t('agent.changed')} {changed.length}
                </span>
              )}
              {Object.keys(issues).length > 0 && (
                <span>
                  {t('agent.issues')} {Object.keys(issues).length}
                </span>
              )}
            </span>
          )}
        </span>
        <ChevronRight className='size-3 shrink-0 group-data-[panel-open]:rotate-90' />
      </CollapsibleTrigger>
      <CollapsibleContent className='max-h-[min(14rem,32vh)] overflow-y-auto px-1 pt-1 select-text'>
        <dl>
          {details.map(
            ([label, value]) =>
              value && (
                <div key={label} className='flex justify-between gap-3'>
                  <dt>{label}</dt>
                  <dd
                    className='min-w-0 text-end wrap-anywhere text-foreground tabular-nums'
                    dir='ltr'
                  >
                    {value}
                  </dd>
                </div>
              ),
          )}
        </dl>
        {decisions.map((q) => (
          <div key={q.block} className='mt-1 border-t pt-1 wrap-anywhere'>
            <div className='flex flex-wrap justify-between gap-x-2'>
              <span dir='ltr'>
                {q.page} · {q.block}
              </span>
              <span>{t(`agent.${q.resolution ?? 'pendingDecision'}`)}</span>
            </div>
            <p className='text-foreground'>{q.question}</p>
            {q.candidate && (
              <p>
                {t('agent.candidate')} · {q.candidate}
              </p>
            )}
          </div>
        ))}
      </CollapsibleContent>
    </Collapsible>
  )
}

/** The agent's turn: its parts in order, then how it ended when not with its answer. */
const AssistantTurn = memo(function AssistantTurn({
  turn,
}: {
  turn: Extract<Turn, { role: 'assistant' }>
}) {
  const { t } = useTranslation()
  const last = turn.parts.at(-1)
  // Something is on its way when nothing shows going on already.
  const waiting =
    turn.state === 'running' &&
    (last === undefined ||
      last.type === 'revisited' ||
      last.type === 'continuing' ||
      (last.type === 'tool' && last.state !== 'running') ||
      (last.type === 'thinking' && last.ended !== null))
  return (
    <div className='grid min-w-0 gap-2'>
      {turn.parts.map((part, index) =>
        part.type === 'text' ? (
          <Markdown key={index} className='text-foreground select-text'>
            {part.text}
          </Markdown>
        ) : part.type === 'continuing' ? (
          <p key={index} role='status' className='text-[11px] text-muted-foreground'>
            {t('agent.continuing', { attempt: part.attempt, limit: part.limit })}
          </p>
        ) : part.type === 'damaged' ? (
          <p key={index} className='text-[11px] text-destructive'>
            {t('agent.unreadable')}
          </p>
        ) : part.type === 'revisited' ? (
          <Fold key={index} label={t('agent.revisited')}>
            <pre className='max-h-52 overflow-auto rounded-md bg-muted p-2 text-[10px] leading-4 wrap-anywhere whitespace-pre-wrap select-text'>
              {JSON.stringify(part.blocks, null, 2)}
            </pre>
          </Fold>
        ) : part.type === 'thinking' ? (
          <Fold
            key={index}
            label={
              part.ended === null
                ? t('agent.thinking')
                : t('agent.thought', {
                    seconds: Math.max(1, Math.round((part.ended - part.started) / 1000)),
                  })
            }
            active={part.ended === null}
          >
            <p className='text-[11px] leading-4 whitespace-pre-wrap text-muted-foreground select-text'>
              {part.text}
            </p>
          </Fold>
        ) : (
          <Fold
            key={index}
            icon={
              part.state === 'running' ? (
                <Spinner className='size-3' />
              ) : part.state === 'done' ? (
                <Check className='size-3 text-emerald-600 dark:text-emerald-400' />
              ) : (
                <X className='size-3 text-destructive' />
              )
            }
            label={t(
              part.state === 'running'
                ? 'agent.using'
                : part.state === 'done'
                  ? 'agent.used'
                  : part.state === 'cancelled'
                    ? 'agent.toolInterrupted'
                    : 'agent.toolFailed',
              { tool: part.tool },
            )}
          >
            <ToolDetails part={part} />
          </Fold>
        ),
      )}
      {waiting && (
        <p className='animate-pulse text-[11px] text-muted-foreground'>{t('agent.working')}</p>
      )}
      {turn.state === 'failed' && (
        <p className='text-xs leading-5 wrap-anywhere text-destructive select-text'>
          {turn.error || t('agent.failed')}
        </p>
      )}
      {turn.state === 'output_limit' && (
        <p role='status' className='text-[11px] leading-4 text-muted-foreground'>
          {t('agent.outputLimit')}
        </p>
      )}
      {turn.state === 'review_paused' && (
        <p role='status' className='text-[11px] leading-4 text-muted-foreground'>
          {t('agent.reviewPaused')}
        </p>
      )}
      {turn.state === 'repetition' && (
        <p className='text-[11px] leading-4 text-muted-foreground'>{t('agent.repetition')}</p>
      )}
      {turn.state === 'cancelled' && (
        <p className='text-[11px] text-muted-foreground'>{t('agent.cancelled')}</p>
      )}
    </div>
  )
})

// A chapter read can be several megabytes. Format it only when expanded,
// and keep the result while other parts of this turn are streaming.
const ToolDetails = memo(function ToolDetails({ part }: { part: Extract<Part, { type: 'tool' }> }) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState(false)
  return (
    <>
      <pre className='max-h-40 overflow-auto rounded-md bg-muted p-2 font-mono text-[10px] leading-4 wrap-anywhere whitespace-pre-wrap text-muted-foreground select-text'>
        {JSON.stringify(part.arguments, null, 2)}
      </pre>
      {part.result != null && (
        <details
          className='mt-1 text-[10px] text-muted-foreground'
          onToggle={(event) => setExpanded(event.currentTarget.open)}
        >
          <summary className='cursor-pointer'>{t('agent.result')}</summary>
          {expanded && (
            <pre className='max-h-52 overflow-auto rounded-md bg-muted p-2 wrap-anywhere whitespace-pre-wrap select-text'>
              {JSON.stringify(part.result, null, 2)}
            </pre>
          )}
        </details>
      )}
      {part.error && (
        <p className='mt-1 text-[11px] leading-4 wrap-anywhere text-destructive select-text'>
          {part.error}
        </p>
      )}
    </>
  )
})

/** A folded row of the agent's turn, as Claude folds its thinking and tool calls: its label, and
 * what it holds once opened. */
function Fold({
  icon,
  label,
  active = false,
  children,
}: {
  icon?: ReactNode
  label: string
  /** Still going, which its label shimmers to show. */
  active?: boolean
  children: ReactNode
}) {
  return (
    <Collapsible>
      <CollapsibleTrigger className='group flex max-w-full min-w-0 items-center gap-1.5 rounded-md py-0.5 text-[11px] text-muted-foreground transition-colors outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/40'>
        {icon}
        <span className={active ? 'animate-pulse truncate' : 'truncate'}>{label}</span>
        <ChevronRight className='size-3 shrink-0 transition-transform group-data-[panel-open]:rotate-90' />
      </CollapsibleTrigger>
      <CollapsibleContent className='pt-1 pl-4'>{children}</CollapsibleContent>
    </Collapsible>
  )
}
