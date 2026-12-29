import { Heading } from '../components/UI';
import { useHistory } from '../history';
import { useText } from '../i18n';
import { PerformanceMetrics, useCharts } from '../components/Performance';
import { HistoryNotice, HistoryTools } from '../components/Range';
import { Chart } from '../components/Chart';

export default function Monitor() {
  const t = useText();
  const h = useHistory('monitor');
  const series = useCharts();
  return (
    <>
      <Heading title={t('monitor')}>
        <HistoryTools history={h} />
      </Heading>
      <HistoryNotice history={h} />
      <PerformanceMetrics history={h} latency />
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
        <Chart
          title={t('scheduling')}
          history={h}
          lines={series.schedule}
          unit={t('req')}
          sub={t('scheduleHint')}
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
    </>
  );
}
