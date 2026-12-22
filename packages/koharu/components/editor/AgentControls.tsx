'use client'

import { useMutation, useQuery } from '@tanstack/react-query'
import {
  BookOpen,
  ChevronDown,
  CircleGauge,
  Languages,
  LayoutPanelTop,
  MessageCircle,
  RefreshCw,
  ScanEye,
  Type,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { useConversation } from '@/lib/agent'
import { modelsKey, refresh } from '@/lib/queries'
import { vendorName } from '@/lib/vendors'
import { commands, type StudioAction } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import { Input } from '@koharu/ui/components/input'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { Spinner } from '@koharu/ui/components/spinner'

const presets = [
  ['polish', Languages],
  ['bubbles', MessageCircle],
  ['lettering', Type],
  ['panels', LayoutPanelTop],
  ['cleanup', ScanEye],
] as const

const trigger =
  'flex h-6 min-w-0 items-center gap-1 rounded-md px-1.5 text-[11px] text-muted-foreground hover:bg-muted hover:text-foreground data-open:bg-muted'

export function AgentPresets({ disabled }: { disabled: boolean }) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger type='button' disabled={disabled} className={trigger}>
        <BookOpen className='size-3.5 shrink-0' />
        <span className='truncate'>{t('agent.presets')}</span>
        <ChevronDown className='size-3 shrink-0' />
      </PopoverTrigger>
      <PopoverContent side='top' align='start' className='w-64 gap-0 p-1'>
        <p className='px-2 py-1.5 text-[11px] text-muted-foreground'>{t('agent.insertPreset')}</p>
        {presets.map(([id, Icon]) => (
          <Button
            key={id}
            type='button'
            variant='ghost'
            size='sm'
            className='h-auto min-h-8 justify-start text-start text-xs whitespace-normal'
            onClick={() => {
              const text = t(`agent.prompts.${id}`, { lng: 'en-US' })
              useConversation.setState(({ prompt }) => ({
                prompt: prompt ? prompt + '\n\n' + text : text,
                workflow: id === 'polish' ? { fluency: { direct_model: null } } : 'general',
              }))
              setOpen(false)
              requestAnimationFrame(() => {
                const input = document.getElementById('agent-message')
                if (!(input instanceof HTMLTextAreaElement)) return
                input.focus()
                if (id === 'polish' && input.value.endsWith(text)) {
                  const note = text.indexOf('•')
                  if (note < 0) return
                  const start = input.value.length - text.length + text.indexOf('\n', note)
                  input.setSelectionRange(start, start)
                  input.scrollTop = input.scrollHeight
                }
              })
            }}
          >
            <Icon className='size-3.5 shrink-0 text-muted-foreground' />
            {t(`agent.${id}`)}
          </Button>
        ))}
      </PopoverContent>
    </Popover>
  )
}

export const studioActionKey = ['manageStudioModel'] as const

const studioModelsKey = ['studioModels'] as const

export function useStudioModel(reference: string | null, busy: boolean) {
  const [open, setOpen] = useState(false)
  const inventory = useQuery({
    queryKey: studioModelsKey,
    enabled: !!reference,
    queryFn: () => commands.listStudioModels(),
    staleTime: 0,
    refetchInterval: (query) => ((open || busy) && !query.state.error ? 10000 : false),
    refetchOnWindowFocus: true,
  })
  // JIT loading may finish between polls, even on a very short request.
  const wasBusy = useRef(busy)
  const { refetch } = inventory
  useEffect(() => {
    if (reference && wasBusy.current && !busy) void refetch()
    wasBusy.current = busy
  }, [busy, refetch, reference])
  const models = inventory.isError ? undefined : inventory.data
  const model =
    models?.find((m) => m.instances.some((i) => 'lmstudio/' + i.id === reference)) ??
    models?.find((m) => 'lmstudio/' + m.key === reference)
  const instance =
    model?.instances.length === 1
      ? model.instances[0]
      : model?.instances.find((i) => 'lmstudio/' + i.id === reference)
  return { model, instance, inventory, open, setOpen }
}

export function StudioControls({
  data: { model, instance, inventory, open, setOpen },
  busy,
  tokens,
}: {
  data: ReturnType<typeof useStudioModel>
  busy: boolean
  tokens?: number | null
}) {
  const { t, i18n } = useTranslation()
  const [context, setContext] = useState('')
  const studio = vendorName('lmstudio', t)
  const change = useMutation({
    mutationKey: studioActionKey,
    mutationFn: (action: StudioAction) => commands.manageStudioModel(action),
    onSettled: () => refresh(studioModelsKey),
  })
  const windowSize = instance?.context
  const fraction = windowSize && tokens != null ? tokens / windowSize : null
  const percent = fraction?.toLocaleString(i18n.language, { style: 'percent' })
  const format = (n: number) => n.toLocaleString(i18n.language)
  const usage =
    tokens == null
      ? null
      : `${t('agent.lastUsage')} · ${format(tokens)}` +
        (windowSize ? ` / ${format(windowSize)} (${percent})` : '')
  const count = context === '' ? null : Number(context)
  const invalid =
    count !== null &&
    (!Number.isSafeInteger(count) || count < 1 || count > (model?.maximum ?? 4294967295))

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next)
        if (next) void inventory.refetch()
      }}
    >
      <PopoverTrigger
        type='button'
        className={trigger}
        aria-label={studio}
        title={studio + ' · ' + (usage ?? t('settings.providers.contextWindow'))}
      >
        {change.isPending ? (
          <Spinner className='size-3.5' />
        ) : (
          <CircleGauge className='size-3.5 shrink-0' />
        )}
        <span dir='ltr' className='truncate tabular-nums'>
          {percent ?? studio}
        </span>
      </PopoverTrigger>
      <PopoverContent
        side='top'
        align='end'
        initialFocus={false}
        className='max-h-[min(26rem,var(--available-height))] w-72 gap-2 overflow-y-auto p-3 text-xs'
      >
        <div className='flex items-center justify-between'>
          <span className='font-medium'>{studio}</span>
          <Button
            size='icon-sm'
            variant='ghost'
            aria-label={t('agent.refresh')}
            disabled={inventory.isFetching || change.isPending}
            onClick={() => void refresh(studioModelsKey, modelsKey)}
          >
            {inventory.isFetching ? <Spinner /> : <RefreshCw className='size-3.5' />}
          </Button>
        </div>
        {model ? (
          <>
            <p className='font-medium wrap-anywhere'>{model.name}</p>
            {model.maximum != null && (
              <p className='text-muted-foreground'>
                {t('agent.maximum')} · {format(model.maximum)}
              </p>
            )}
            {usage && <p className='text-muted-foreground'>{usage}</p>}
            {fraction !== null && (
              <div className='h-1.5 overflow-hidden rounded-full bg-muted'>
                <div
                  className={fraction >= 0.9 ? 'h-full bg-amber-500' : 'h-full bg-primary'}
                  style={{ width: Math.min(fraction * 100, 100) + '%' }}
                />
              </div>
            )}
            {model.instances.length === 0 ? (
              <form
                className='grid gap-2'
                onSubmit={(event) => {
                  event.preventDefault()
                  if (!busy && !invalid && !change.isPending)
                    change.mutate({ kind: 'load', model: model.key, context: count })
                }}
              >
                <label className='grid gap-1'>
                  {t('settings.providers.contextWindow')}
                  <Input
                    type='number'
                    min={1}
                    max={model.maximum ?? undefined}
                    value={context}
                    placeholder={t('inference.providerDefault')}
                    onChange={(e) => setContext(e.target.value)}
                    aria-invalid={invalid}
                  />
                </label>
                <Button type='submit' size='sm' disabled={busy || invalid || change.isPending}>
                  {t('agent.load')}
                </Button>
              </form>
            ) : (
              model.instances.map((item) => (
                <div key={item.id} className='flex items-center gap-2 border-t pt-2'>
                  <div className='min-w-0 flex-1'>
                    <p dir='ltr' className='text-[11px] wrap-anywhere text-muted-foreground'>
                      {item.id}
                    </p>
                    {item.context != null && (
                      <p>
                        {t('settings.providers.contextWindow')} · {format(item.context)}
                      </p>
                    )}
                  </div>
                  <Button
                    size='sm'
                    variant='outline'
                    disabled={busy || change.isPending}
                    onClick={() => change.mutate({ kind: 'unload', instance: item.id })}
                  >
                    {t('agent.unload')}
                  </Button>
                </div>
              ))
            )}
          </>
        ) : inventory.isPending ? (
          <Spinner />
        ) : (
          <p>{t('agent.studioUnavailable')}</p>
        )}
      </PopoverContent>
    </Popover>
  )
}
