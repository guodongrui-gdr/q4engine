export default {
  chatContext: ['本次上下文', 'Reported context'],
  chatRemaining: ['剩余 {{tokens}} token', '{{tokens}} tokens left'],
  chatSpeedCurve: ['生成速度趋势', 'Decode speed trend'],
  replyCompareTitle: ['对比回复', 'Compare replies'],
  replyDetailsTitle: ['回复详情', 'Reply details'],
  replyVersionN: ['版本 {{n}}', 'Version {{n}}'],
  replyUse: ['切换到此回复', 'Use this reply'],
  replyRestore: ['恢复此版参数', 'Restore settings'],
  replyDifferent: ['参数不同', 'Different setting'],
  replyViewMode: ['显示方式', 'Display mode'],
  replyViewMarkdown: ['Markdown', 'Markdown'],
  replyViewPlain: ['纯文本', 'Plain'],
  replyViewDiff: ['差异对比', 'Diff'],
  replyDiffSame: ['两版回复正文完全一致。', 'Both replies have identical text.'],
  replyRestoreHint: [
    '恢复此版的采样参数、系统提示词和工具定义。',
    'Restore sampling settings, system prompt and tool definitions for this reply.',
  ],
  chat_invalid: [
    '请求参数无效，请检查采样参数和工具定义。',
    'Invalid request. Check sampling settings and tool definitions.',
  ],
  chat_context: [
    '超过上下文上限，请缩短对话或减少最大输出 token。',
    'Context limit exceeded. Shorten the conversation or reduce the output token limit.',
  ],
  chat_busy: ['服务繁忙，请稍后重试或检查排队情况。', 'Service busy. Retry later or check the queue.'],
  chat_timeout: [
    '等待模型响应超时，请减少输入或输出长度后重试。',
    'Response timed out. Retry with a shorter input or output.',
  ],
  chat_auth: [
    '推理鉴权失败，请检查后台与引擎的推理密钥。',
    'Authentication failed. Check the inference key on the Console and engine.',
  ],
  chat_unavailable: [
    '模型尚未就绪，请检查服务状态后重试。',
    'Model unavailable. Check the service before retrying.',
  ],
  chat_size: [
    '请求内容过大，请缩短对话或精简工具定义。',
    'Request too large. Shorten the chat or reduce the tool definitions.',
  ],
  chat_interrupted: [
    '生成中断，请检查服务状态后重试。',
    'Stream interrupted. Check the service before retrying.',
  ],
  chat_network: [
    '无法连接后台，请检查网络后重试。',
    'Could not reach the Console. Check the connection and retry.',
  ],
  chatPromptTemplates: ['测试提示词', 'Test prompts'],
  chatCodeTest: ['代码', 'Code'],
  chatMathTest: ['数学', 'Math'],
  chatLongTest: ['长文本', 'Long text'],
  chatToolTest: ['工具调用', 'Tool call'],
  chatCodePrompt: [
    '请用 Python 编写一个带容量限制的最近最少使用缓存，解释时间复杂度并附上两个边界测试。',
    'Implement a bounded least recently used cache in Python. Explain the time complexity and include two boundary tests.',
  ],
  chatMathPrompt: [
    '一列火车长 240 米，以每小时 72 千米的速度通过一座桥。从车头上桥到车尾离桥用时 52 秒。桥长多少米？请写出计算过程。',
    'A 240 m train crosses a bridge at 72 km/h. It takes 52 s from the front entering to the rear leaving. How long is the bridge? Show the calculation.',
  ],
  chatLongPrompt: [
    '以下是一组设备监测记录。请找出唯一一次报警的记录编号，并核对它前后两条记录的温度。',
    'Find the only alarm in the device readings below. Give its record number and the temperatures immediately before and after it.',
  ],
  chatToolPrompt: [
    '请调用 lookup_temperature 查询 sensor-12 的当前温度，不要猜测结果。',
    'Call lookup_temperature to get the current temperature of sensor-12. Do not guess the result.',
  ],
  chatTrace: ['查看本次请求', 'View this request'],
  chatTraceMissing: [
    '引擎未返回请求编号，请检查是否启用了请求跟踪。',
    'The engine returned no request ID. Check that request tracking is enabled.',
  ],
  chatCompareTitle: ['对比两组参数', 'Compare two settings'],
  chatCompareHint: [
    '按 A、B 顺序发送两次相同的对话。两次共用当前系统提示词、工具和对话历史。第二次可能命中缓存。停止或第一次失败时不会继续发送。',
    'Send the same conversation twice, A then B. Both use the current system prompt, tools and chat history. B may reuse the cache. Stopping or a failed first request cancels the second.',
  ],
  chatCompareStart: ['发送两次并对比', 'Send both and compare'],
  chatCompareA: ['A · 当前参数', 'A · Current settings'],
  chatCompareB: ['B · 对比参数', 'B · Alternate settings'],
  chatToolConflict: [
    '请先清空自定义工具定义，再插入工具调用示例。',
    'Clear the custom tool definitions before inserting the tool example.',
  ],
} as const;
