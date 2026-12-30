import monitorResources from './monitorResources';

export default {
  ...monitorResources,
  monitorQuality: ['请求质量', 'Request quality'],
  monitorSource: ['按结束时间统计 · SQLite', 'By finish time · SQLite'],
  monitorRefresh: ['刷新请求统计', 'Refresh request statistics'],
  monitorNoEnd: ['所选时段没有已知结果的请求。', 'No recorded outcomes in this interval.'],
  monitorLimited: [
    '所选时段超出了请求明细保留期限，统计仅包括仍可查询的记录。',
    'This interval extends beyond request retention. Only saved records are included.',
  ],
  monitorCoverage: [
    '此时段内上报缺失 {{lost}} 条，另有 {{unknown}} 条请求结果未知。以下统计仅计入已知结果。',
    '{{lost}} records reported missing and {{unknown}} outcomes unknown in this interval. Only known outcomes are counted.',
  ],
  monitorTotal: ['已结束请求', 'Finished requests'],
  monitorOutcomes: ['请求结果与占比', 'Outcomes and shares'],
  monitorShare: ['排队时间占比', 'Queue time share'],
  monitorShareHint: [
    '成功请求中，等待准入和等待 Prefill 的时间之和占总耗时的比例。',
    'Admission and Prefill waits as a share of total elapsed time across successful requests.',
  ],
  monitorDistribution: ['成功请求的延迟与生成速度', 'Latency and speed of successful requests'],
  monitorMeasure: ['指标', 'Metric'],
  monitorCount: ['样本数', 'Samples'],
  monitorAverage: ['平均', 'Mean'],
  monitorSampleNote: [
    '每项只统计有对应测量值的成功请求。生成速度为各请求的 Decode 速度，输出不足两个 token 时不计入速度和 TPOT。',
    'Each metric uses successful requests with a measurement. Decode speed is per request. Speed and TPOT exclude replies with fewer than two tokens.',
  ],
  monitorDiagnostics: ['性能诊断', 'Diagnostics'],
  monitorCompared: ['对比上一等长时段', 'Previous interval of the same length'],
  monitorPrevious: ['查看上个时段', 'View previous interval'],
  monitorCriteria: [
    '仅比较两个时段各至少有 {{n}} 个样本且上期 P95 大于零的指标。P95 增幅达到 {{rate}} 且增加至少 {{ms}} 时提示。',
    'Compare metrics with at least {{n}} samples per interval and a positive prior P95. Flag a P95 increase of at least {{rate}} and {{ms}}.',
  ],
  monitorIncomplete: [
    '当前或上个时段的请求记录不完整，已暂停 P95 对比。',
    'Request records are incomplete in one or both intervals. P95 comparison is unavailable.',
  ],
  monitorInsufficient: [
    '暂无足够样本或有效的上期 P95 可供对比。',
    'Not enough samples or no valid previous P95 for comparison.',
  ],
  monitorWithin: ['可对比的 P95 指标均未达到提示阈值。', 'No comparable P95 crossed the alert threshold.'],
  monitorQueueHint: [
    '查看等待准入和等待 Prefill 的请求数，再对照 KV Cache 余量。',
    'Inspect admission and Prefill queues alongside free KV Cache pages.',
  ],
  monitorLatencyHint: [
    '查看慢请求的阶段耗时，对照输入长度和当时的并发数。',
    'Inspect slow requests by stage, input length and concurrency.',
  ],
  monitorOutcomeHint: [
    '打开对应请求，核对 HTTP 状态及结束原因。',
    'Open affected requests to inspect their HTTP status and finish reason.',
  ],
  monitorSchedule: ['查看调度趋势', 'View scheduler trends'],
  monitorSlowest: ['查看最慢的成功请求', 'View slowest successful requests'],
  httpConnections: ['HTTP 连接数', 'HTTP connections'],
} as const;
