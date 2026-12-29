import { type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { common, createLowlight } from 'lowlight';
import type { RootContent } from 'hast';
import { CodeCopy } from './CodeCopy';

const highlighter = createLowlight(common);
function highlighted(nodes: RootContent[]): ReactNode {
  return nodes.map((node, i) => {
    if (node.type === 'text') return node.value;
    if (node.type !== 'element') return null;
    const names = node.properties.className;
    return (
      <span key={i} className={Array.isArray(names) ? names.join(' ') : undefined}>
        {highlighted(node.children)}
      </span>
    );
  });
}

export default function Markdown({ value }: { value: string }) {
  return (
    <div className="markdown">
      <ReactMarkdown
        skipHtml
        remarkPlugins={[remarkGfm]}
        disallowedElements={['img', 'input', 'source', 'video', 'audio', 'iframe', 'script', 'style']}
        components={{
          a: ({ children }) => <span className="blue">{children}</span>,
          pre: ({ children }) => <div className="pre-wrap">{children}</div>,
          code: ({ className, children }) => {
            const language = /language-([\w+-]+)/.exec(className ?? '')?.[1];
            const code = String(children);
            if (!language && !code.endsWith('\n')) return <code>{children}</code>;
            let output: ReactNode = code;
            if (language && code.length < 32_000 && highlighter.registered(language)) {
              try {
                output = highlighted(highlighter.highlight(language, code).children);
              } catch {
                /* Render plain text. */
              }
            }
            return (
              <CodeCopy title={<span>{language}</span>} className="code-heading">
                <code>{output}</code>
              </CodeCopy>
            );
          },
        }}
      >
        {value}
      </ReactMarkdown>
    </div>
  );
}
