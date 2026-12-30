export default {
  traceTimeMode: ['请求与时段的关系', 'Match requests by time'],
  traceStart: ['时段内开始', 'Started in range'],
  traceEnd: ['时段内结束', 'Ended in range'],
  traceOverlap: ['时段内运行过', 'Active at any point'],
  tracePause: ['暂停刷新', 'Pause updates'],
  traceResume: ['恢复刷新', 'Resume updates'],
  tracePaused: [
    '列表已暂停在 {{time}}。当前实例新增 {{count}} 条完结记录，未按筛选条件过滤。',
    'List paused at {{time}}. The instance has {{count}} new completions across all filters.',
  ],
  tracePausedChanged: [
    '列表已暂停在 {{time}}。运行实例已变化，请恢复刷新。',
    'List paused at {{time}}. The engine run changed. Resume to see the new run.',
  ],
  traceAwaiting: [
    '正在等待请求记录。控制台定期读取指标，若记录已过期或跟踪中断，详情可能不可用。',
    'Waiting for the next sample. Details may be unavailable if the record expired or tracking stopped.',
  ],
  traceUnclassified: ['未归类耗时', 'Unclassified time'],
  traceOverlapNote: [
    '各阶段耗时之和超过总耗时，可能有重叠，无法按比例显示。',
    'The measured stages exceed the total duration and may overlap. The proportion chart is hidden.',
  ],
  traceInvalidTime: ['请输入非负的最短耗时。', 'Enter a nonnegative minimum duration.'],
  issues: ['仅异常请求', 'Issues only'],
  traceExport: ['导出请求记录', 'Export requests'],
  traceExportCsv: ['导出 CSV', 'Export CSV'],
  traceExportJson: ['导出 JSON', 'Export JSON'],
} as const;
