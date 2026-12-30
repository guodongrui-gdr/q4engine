export default {
  modelPresets: ['启动方案', 'Launch presets'],
  modelPresetChoose: ['选择已存方案', 'Choose a saved preset'],
  modelPresetLoad: ['载入参数', 'Load settings'],
  modelPresetDelete: ['删除方案', 'Delete preset'],
  modelPresetName: ['方案名称', 'Preset name'],
  modelPresetExample: ['方案名称，例如「低延迟」', 'Preset name, e.g. Low latency'],
  modelPresetSave: ['保存方案', 'Save preset'],
  modelPresetReplace: ['覆盖方案', 'Replace preset'],
  modelPresetHint: [
    '方案保留这组参数。要在下次启动时使用，请点击底部的「保存」。',
    'Presets store these settings. Choose Save at the bottom to use them at the next launch.',
  ],
  modelPresetFull: [
    '此模型已保存 32 个方案。请覆盖或删除已有方案。',
    'This model has 32 presets. Replace a preset or delete one to make room.',
  ],
  modelPresetDeleteConfirm: [
    '确定删除「{{name}}」？下次启动配置保持不变。',
    'Delete “{{name}}”? The next launch settings will stay the same.',
  ],
  modelPresetReplaceConfirm: [
    '用当前表单中的参数覆盖「{{name}}」？',
    'Replace “{{name}}” with the settings in this form?',
  ],
  modelPresetLoaded: ['已将「{{name}}」载入表单。', 'Loaded “{{name}}” into the form.'],
  modelPresetSaved: ['已保存方案「{{name}}」。', 'Saved preset “{{name}}”.'],
  modelPresetDeleted: ['已删除方案「{{name}}」。', 'Deleted preset “{{name}}”.'],
  modelPresetConflict: [
    '方案列表可能已变化。请核对后重试。',
    'The presets may have changed. Check the list and try again.',
  ],
} as const;
