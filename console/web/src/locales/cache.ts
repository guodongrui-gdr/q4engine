export default {
  cacheHistoryOnly: [
    '历史视图只显示所选范围内的采样。重置会话缓存前，请先返回当前实例。',
    'This view shows only the selected samples. Return to the current instance to reset its session cache.',
  ],
  cacheBackToLive: ['返回当前实例', 'Back to current instance'],
  cacheStarted: ['启动时间（估算）', 'Estimated start time'],
  cachePeaks: ['采样峰值', 'Sampled peaks'],
  cachePeakHint: [
    '已用峰值包含可回收页。其余曲线显示各区间的最后一次采样。',
    'Peak usage includes reclaimable pages. Other lines show the last sample in each interval.',
  ],
  cacheUsedPeak: ['已用页峰值', 'Peak used pages'],
  cacheSlotPeak: ['已用槽峰值', 'Peak used slots'],
} as const;
