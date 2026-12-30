import launchPresets from './launchPresets';

export default {
  ...launchPresets,
  modelNextLaunch: ['下次启动', 'Next launch'],
  modelCurrentValue: ['当前生效', 'Current value'],
  modelParameter: ['参数', 'Setting'],
  modelShowChanges: ['仅查看 {{n}} 项已知变更', 'Show only known changes ({{n}})'],
  modelPresetCount: ['已存 {{n}} 个方案', 'Saved presets · {{n}}'],
  modelAutoSize: ['自动规划', 'Automatic'],
  modelSavedOverride: ['沿用在线修改', 'Saved override'],
  modelLostOverride: ['原在线修改失效', 'Override removed'],
  modelLaunchDefault: ['启动时确定', 'Set at startup'],
  modelPreviewHint: [
    '仅比较可读取的参数。引擎启动后会确定默认值和自动规划的容量。',
    'Only available settings are shown. The engine resolves defaults and automatic sizes at startup.',
  ],
  modelNoCurrent: [
    '当前配置暂时无法读取，仅显示已知的启动参数。',
    'Current settings are unavailable. The preview shows known launch settings only.',
  ],
  modelLaunchUnknown: [
    '操作结果尚未确认。请先检查服务状态，再决定是否重试。',
    'The outcome is unknown. Check the service state before retrying.',
  ],
  modelConflict: [
    '请核对当前实例和启动配置后重新确认。',
    'Review the current instance and launch settings before confirming again.',
  ],
  modelSaveConflict: [
    '启动配置可能已更改。请关闭窗口，重新扫描并核对最新设置。',
    'Launch settings may have changed. Close this dialog, rescan and review the latest settings.',
  ],
  modelPreparing: ['正在检查启动参数', 'Checking launch settings'],
  modelWaitingGpu: ['正在等待 GPU 空闲', 'Waiting for an idle GPU'],
  modelSpawning: ['正在创建服务进程', 'Starting the engine process'],
  modelLoading: ['正在加载模型', 'Loading the model'],
  modelElapsed: ['已用时 {{elapsed}}', 'Elapsed {{elapsed}}'],
  modelBenchmarkingHint: [
    '正在执行性能测试，GPU 独占期间无法启动或切换受管推理服务。',
    'A benchmark holds exclusive GPU access. Managed service actions are paused until it finishes.',
  ],
  engineLog: ['引擎日志', 'Engine log'],
  engineLogReadonly: [
    '只读查看最近的引擎日志输出，敏感凭据已自动脱敏。',
    'Read-only view of recent engine log output. Sensitive credentials are redacted automatically.',
  ],
  engineLogDisabled: [
    '未启用引擎日志采集。启动 Console 时指定 --engine-log <路径> 后可在此查看。',
    'Engine log capture is not configured. Start Console with --engine-log <path> to view logs here.',
  ],
  engineLogEmpty: ['日志文件当前为空。', 'The engine log file is currently empty.'],
  engineLogTruncated: ['仅显示末尾部分日志', 'Showing latest tail only'],
  engineLogLines: ['最近 {{n}} 行', 'Latest {{n}} lines'],
} as const;
