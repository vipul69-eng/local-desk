import { useEffect, useState } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { ChatView } from "./components/ChatView";
import { ModelSetupCard } from "./components/ModalSetupCard";
import { QuickBarView } from "./components/QuickBarView";
import { ScreenOverlayView } from "./components/ScreenOverlayView";
import { useLocalAi } from "./hooks/useLocalAi";
import "./styles.css";

type Theme = "light" | "dark";

const CURRENT_WINDOW_LABEL = getCurrentWindow().label;

function getInitialTheme(): Theme {
  let theme: Theme = "light";
  try {
    theme = localStorage.getItem("local_desk_theme") === "dark" ? "dark" : "light";
  } catch {
    // Keep the default light theme when storage is unavailable.
  }
  if (CURRENT_WINDOW_LABEL !== "screen-overlay") {
    document.documentElement.dataset.theme = theme;
  }
  return theme;
}

function MainWindowApp() {
  const [theme, setTheme] = useState<Theme>(getInitialTheme);
  const ai = useLocalAi();

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("local_desk_theme", theme);
    } catch {
      // Theme still applies for this session when storage is unavailable.
    }
  }, [theme]);

  if (ai.loadingInit) {
    return (
      <div className="craft-root">
        <div className="ambient-glow" aria-hidden="true" />
        <div className="loading-screen">Opening Local Desk</div>
      </div>
    );
  }

  if (!ai.modelReady) {
    return (
      <ModelSetupCard
        downloadedBytes={ai.downloadedBytes}
        totalBytes={ai.totalBytes}
        speedBps={ai.speedBps}
        downloadStatus={ai.downloadStatus}
        isDownloading={ai.isDownloading}
        error={ai.error}
        onStartOrResume={ai.startOrResumeDownload}
        onPause={ai.pauseDownload}
      />
    );
  }

  return (
    <ChatView
      theme={theme}
      onToggleTheme={() => setTheme((current) => (current === "dark" ? "light" : "dark"))}
      serverStatus={ai.serverStatus}
      allowOnlineTools={ai.allowOnlineTools}
      assistantMode={ai.assistantMode}
      onSelectMode={ai.setAssistantMode}
      language={ai.language}
      onSelectLanguage={ai.setLanguage}
      userName={ai.userName}
      onSaveUserName={ai.saveUserProfile}
      threads={ai.threads}
      activeThreadId={ai.activeThreadId}
      messages={ai.messages}
      isStreaming={ai.isStreaming}
      error={ai.error}
      timers={ai.timers}
      onSend={ai.sendMessage}
      onStop={ai.stopGeneration}
      onNewChat={ai.startNewChat}
      onSelectThread={ai.selectThread}
      onRenameThread={ai.renameThread}
      onDeleteThread={ai.deleteThread}
      onReconnect={ai.reconnectAssistant}
      onToggleOnlineTools={ai.toggleOnlineTools}
      onDismissTimer={ai.dismissTimer}
      onReportError={ai.reportClientError}
      onDismissError={ai.dismissError}
    />
  );
}

export default function App() {
  if (CURRENT_WINDOW_LABEL === "screen-overlay") {
    return <ScreenOverlayView />;
  }

  if (CURRENT_WINDOW_LABEL === "quick-bar") {
    getInitialTheme();
    return <QuickBarView />;
  }

  return <MainWindowApp />;
}
