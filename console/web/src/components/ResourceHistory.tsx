import { useMemo } from 'react';
import { Activity, ChevronRight } from 'lucide-react';
import { clock, dash, duration, exactTime, gib, known, num, ratio } from '../format';
import type { Historical } from '../history';
import { useText } from '../i18n';
import { peakRequestHref, peakValue, summarizeResources, type ResourcePeak } from '../resources';
import { Chart } from './Chart';
import { Panel } from './UI';
import './resource-history.css';

export function PeakEntry({
  title,
  peak,
  history,
  format = num,
  unit,
}: {
  title: string;
  peak?: ResourcePeak;
  history: Historical;
  format?: (value: number) => string;
  unit?: string;
}) {
  const t = useText();
  const date = history.range.end_ms - history.range.start_ms >= 86_400_000;
  return (
    <div>
      <dt>{title}</dt>
      <dd>
        {peak ? format(peak.value) : dash} {peak && unit && <small>{unit}</small>}
        {peak && (
          <a
            className="text-link"
            href={peakRequestHref(history.filter, peak)}
            title={exactTime(peak.ts)}
            aria-label={t('resourcePeakTime', { name: title, time: exactTime(peak.ts) })}
          >
            {clock(peak.ts, date)}
            <ChevronRight size={13} />
          </a>
        )}
      </dd>
    </div>
  );
}

export function ResourceHistory({ history: h }: { history: Historical }) {
  const t = useText();
  const { peaks, partial, averagePower, powerSeconds, averageUtilization, tokensPerJoule } = useMemo(
    () => summarizeResources(h.points),
    [h.points],
  );
  const gpu =
    peaks.used_bytes || peaks.utilization || peaks.power_w || peaks.temperature_c || peaks.clock_mhz;
  const usage =
    peaks.utilization || h.points.some((p) => known(ratio(peakValue(p, 'used_bytes'), p.gpu?.total_bytes)));
  const thermals = peaks.temperature_c || peaks.clock_mhz;
  const chartCount = Number(!!usage) + Number(!!peaks.power_w) + Number(!!thermals);
  const avgUtil = known(averageUtilization)
    ? ' · ' + t('resourceAverageUtil', { value: num(averageUtilization, 1) + '%' })
    : '';
  if (!h.points.length) return null;
  return (
    <>
      <Panel title={t('resourceHistory')} icon={Activity} sub={t('resourcePeakHint')}>
        <dl className={'resource-summary ' + (gpu ? 'grid-four' : 'grid-three')}>
          <PeakEntry history={h} title={t('resourceAdmission')} peak={peaks.admission_waiting_requests} />
          <PeakEntry history={h} title={t('resourcePrefill')} peak={peaks.scheduler_waiting_requests} />
          <PeakEntry history={h} title={t('resourcePages')} peak={peaks.kv_pages_used} />
          {gpu && (
            <>
              <PeakEntry
                history={h}
                title={t('resourceVram')}
                peak={peaks.used_bytes}
                format={gib}
                unit="GiB"
              />
              <PeakEntry history={h} title={t('resourceUtil')} peak={peaks.utilization} unit="%" />
              <PeakEntry history={h} title={t('resourceTemperature')} peak={peaks.temperature_c} unit="°C" />
              <PeakEntry history={h} title={t('resourcePower')} peak={peaks.power_w} unit="W" />
              <div>
                <dt>{t('resourcePowerMean')}</dt>
                <dd>
                  {num(averagePower, 1)} {known(averagePower) && <small>W</small>}
                  {powerSeconds > 0 && (
                    <span className="caption">
                      {t('resourcePowerCoverage', { duration: duration(powerSeconds * 1000) })}
                    </span>
                  )}
                </dd>
              </div>
              <div>
                <dt>{t('resourceEfficiency')}</dt>
                <dd>
                  {known(tokensPerJoule) && tokensPerJoule > 0 && tokensPerJoule < 0.001
                    ? '<0.001'
                    : num(tokensPerJoule, 3)}{' '}
                  {known(tokensPerJoule) && <small>tok/J</small>}
                </dd>
              </div>
            </>
          )}
        </dl>
        <p className="caption resource-note">
          {gpu
            ? t('resourcePowerNote')
            : t(h.activeSource === 'prometheus' ? 'resourcePrometheus' : 'resourceNoGpu')}
          {partial && <span className="amber"> {t('resourcePartial')}</span>}
        </p>
      </Panel>
      {chartCount > 0 && (
        <div className={chartCount >= 2 ? 'grid-two resource-charts' : 'stack'}>
          {usage && (
            <Chart
              title={t('resourceUse')}
              sub={t('resourceBucket') + avgUtil}
              history={h}
              unit="%"
              lines={[
                {
                  key: 'utilization',
                  title: t('gpuUtilization'),
                  color: 'accent',
                  value: (p) => peakValue(p, 'utilization'),
                },
                {
                  key: 'memory',
                  title: t('memory'),
                  color: 'violet',
                  value: (p) => {
                    const fraction = ratio(peakValue(p, 'used_bytes'), p.gpu?.total_bytes);
                    return known(fraction) ? fraction * 100 : null;
                  },
                },
              ]}
            />
          )}
          {peaks.power_w && (
            <Chart
              title={t('power')}
              sub={t('resourceBucket')}
              history={h}
              unit="W"
              lines={[
                { key: 'power', title: t('power'), color: 'amber', value: (p) => peakValue(p, 'power_w') },
              ]}
            />
          )}
          {thermals && (
            <Chart
              title={t('resourceThermals')}
              sub={t('resourceBucket')}
              history={h}
              unit="°C / MHz"
              dual
              lines={[
                {
                  key: 'temperature_c',
                  title: t('temperature') + ' (°C)',
                  color: 'red',
                  unit: '°C',
                  value: (p) => peakValue(p, 'temperature_c'),
                },
                {
                  key: 'clock_mhz',
                  title: t('frequency') + ' (MHz)',
                  color: 'blue',
                  unit: 'MHz',
                  value: (p) => peakValue(p, 'clock_mhz'),
                },
              ]}
            />
          )}
        </div>
      )}
    </>
  );
}
