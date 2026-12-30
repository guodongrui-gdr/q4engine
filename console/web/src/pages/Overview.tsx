import { Heading } from '../components/UI';
import { useHistory } from '../history';
import { useText } from '../i18n';
import {
  Board,
  CacheUsage,
  PerformanceMetrics,
  Scheduling,
  Speculation,
  Trend,
} from '../components/Performance';
import { HistoryNotice, HistoryTools } from '../components/Range';
import { RecentEvents } from '../components/Events';
import { RecentRequests } from '../components/TraceTable';

export default function Overview() {
  const t = useText();
  const h = useHistory('overview');
  return (
    <>
      <Heading title={t('overview')}>
        <HistoryTools history={h} />
      </Heading>
      <HistoryNotice history={h} />
      <PerformanceMetrics history={h} />
      <div className="grid-main">
        <Trend history={h} />
        <Board history={h} />
      </div>
      <div className="grid-three">
        <CacheUsage history={h} />
        <Scheduling history={h} />
        <Speculation history={h} />
      </div>
      <RecentEvents history={h} />
      <RecentRequests filter={h.filter} />
    </>
  );
}
