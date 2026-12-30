export type QuickBarIconName =
  | "screen"
  | "mic"
  | "speaker"
  | "speakerOff"
  | "refresh"
  | "globe"
  | "pin"
  | "open"
  | "close"
  | "send"
  | "stop"
  | "check"
  | "loading"
  | "chevronDown";

export function QuickBarIcon({
  name,
  size = 16,
  className,
}: {
  name: QuickBarIconName;
  size?: number;
  className?: string;
}) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {name === "screen" && (
        <>
          <rect x="2.5" y="3.75" width="19" height="13.5" rx="2.2" />
          <path d="M8.5 20.25h7M12 17.25v3" />
          <path d="M8.2 10.5s1.6-2.4 3.8-2.4 3.8 2.4 3.8 2.4-1.6 2.4-3.8 2.4-3.8-2.4-3.8-2.4Z" />
          <circle cx="12" cy="10.5" r="1.1" fill="currentColor" />
        </>
      )}
      {name === "mic" && (
        <>
          <rect x="9" y="3" width="6" height="11" rx="3" />
          <path d="M5 11a7 7 0 0 0 14 0" />
          <path d="M12 18v3M8.5 21h7" />
        </>
      )}
      {name === "speaker" && (
        <>
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
          <path d="M15.5 8.5a5 5 0 0 1 0 7" />
          <path d="M18.8 5.8a9 9 0 0 1 0 12.4" />
        </>
      )}
      {name === "speakerOff" && (
        <>
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
          <path d="m22 9-6 6M16 9l6 6" />
        </>
      )}
      {name === "refresh" && (
        <>
          <path d="M20 11a8 8 0 1 0 2 5.3" />
          <path d="M20 4v7h-7" />
        </>
      )}
      {name === "globe" && (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M3 12h18" />
          <path d="M12 3a14.5 14.5 0 0 1 0 18 14.5 14.5 0 0 1 0-18" />
        </>
      )}
      {name === "pin" && (
        <>
          <path d="m16 3 5 5-4 1-4 4-1 4-5-5 4-1 4-4 1-4Z" />
          <path d="m2 22 7-7" />
        </>
      )}
      {name === "open" && (
        <>
          <path d="M14 3h7v7M10 14 21 3" />
          <path d="M19 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h6" />
        </>
      )}
      {name === "close" && <path d="m18 6-12 12M6 6l12 12" />}
      {name === "send" && (
        <>
          <path d="M12 19V5" />
          <path d="m6 11 6-6 6 6" />
        </>
      )}
      {name === "stop" && <rect x="7" y="7" width="10" height="10" rx="1.5" />}
      {name === "check" && <path d="m5 12 4 4L19 6" />}
      {name === "loading" && (
        <>
          <circle cx="12" cy="12" r="9" opacity="0.25" />
          <path d="M21 12a9 9 0 0 0-9-9" />
        </>
      )}
      {name === "chevronDown" && <path d="m6 9 6 6 6-6" />}
    </svg>
  );
}
