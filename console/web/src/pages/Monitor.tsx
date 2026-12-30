import { Heading } from '../components/UI';
import { known, metric } from '../format';
import { useHistory } from '../history';
import { useText } from '../i18n';
import { PerformanceMetrics, useCharts } from '../components/Performance';
import { HistoryNotice, HistoryTools } from '../components/Range';
import { Chart, gauge } from '../components/Chart';
import { RequestStatistics } from '../components/RequestStatistics';
import { ResourceHistory } from '../components/ResourceHistory';
import type { Sample } from '../types';

export default function Monitor() {
  const t = useText();
  const h = useHistory('monitor');
  const series = useCharts();
  const hasConnections = h.points.some((p) =>
    known(p.peaks?.connections_active ?? metric(p, 'connections_active')),
  );
  const queuePeaks = [
    ...series.schedule.map((line) => ({
      ...line,
      value: (p: Sample) => p.peaks?.[line.key] ?? line.value(p),
    })),
    ...(hasConnections
      ? [
          {
            ...gauge('connections_active', t('httpConnections'), 'teal'),
            value: (p: Sample) => p.peaks?.connections_active ?? metric(p, 'connections_active'),
          },
        ]
      : []),
  ];
  return (
    <>
      <Heading title={t('monitor')}>
        <HistoryTools history={h} />
      </Heading>
      <HistoryNotice history={h} />
      <PerformanceMetrics history={h} latency />
      <RequestStatistics history={h} />
      <div className="grid-two">
        <Chart title={t('throughput')} history={h} lines={series.throughput} unit="tok/s" dual />
        <Chart
          title={t('latency')}
          history={h}
          lines={series.latency}
          unit="ms"
          dual
          sub={t('completionNote')}
        />
      </div>
      <div id="monitor-scheduler" className="grid-two" tabIndex={-1}>
        <Chart
          title={t('scheduling')}
          history={h}
          lines={queuePeaks}
          unit={t('req')}
          sub={t('resourceBucket') + ' · ' + t('scheduleHint')}
        />
        <Chart
          title={t('deferred')}
          history={h}
          lines={series.deferrals}
          unit={t('count')}
          sub={t('deferredHint')}
        />
        <Chart title={t('speculative')} history={h} lines={series.speculative(h.points)} unit="%" />
        <Chart
          title={t('issueHistory')}
          history={h}
          lines={series.issues}
          unit={t('count')}
          sub={t('errorNote')}
        />
      </div>
      <ResourceHistory history={h} />
    </>
  );
}
