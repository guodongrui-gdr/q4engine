export default {
  overviewMinute: ['近 1 分钟均值', '1 min mean'],
  overviewLastActive: ['上次非零', 'Last nonzero'],
  overviewLastSample: ['上次有效值', 'Last reading'],
  overviewMean: ['所选时段均值', 'Period mean'],
  overviewMeanNote: [
    '吞吐按采样时长加权，延迟按已完结请求的样本数加权。无样本的区间不参与计算。',
    'Throughput is weighted by sampled seconds and latency by observations from finished requests. Missing intervals are excluded.',
  ],
  overviewHistory: ['历史', 'History'],
  overviewBackLive: ['返回实时视图', 'Back to live'],
  overviewHistoricalSample: ['时段内最后采样', 'Last sample in range'],
  overviewLaunchTotals: ['截至该采样的运行累计值', 'Run totals at this sample'],
  overviewPartial: ['部分区间的统计不完整', 'Some intervals are incomplete'],
  overviewPeak: ['时段峰值', 'Peak in range'],
  overviewObserved: ['最近采样', 'Last observed'],
} as const;
