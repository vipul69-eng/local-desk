export type AttachmentIconKind = "document" | "image";

interface Props {
  kind: AttachmentIconKind;
  size?: number;
}

export function AttachmentIcon({ kind, size = 16 }: Props) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {kind === "document" && (
        <>
          <path d="M7 3.75h7l4 4v12.5H7a2 2 0 0 1-2-2v-12.5a2 2 0 0 1 2-2Z" />
          <path d="M14 3.75v4h4M8.5 12h7M8.5 15.5h7" />
        </>
      )}
      {kind === "image" && (
        <>
          <rect x="3.75" y="4.75" width="16.5" height="14.5" rx="3" />
          <circle cx="9" cy="9.5" r="1.4" />
          <path d="m5 17 4.2-4.1a1.8 1.8 0 0 1 2.5 0l1.2 1.2 1.1-1.1a1.8 1.8 0 0 1 2.5 0l2.5 2.4" />
        </>
      )}
    </svg>
  );
}
