import { AlertTriangle, RotateCcw } from "lucide-react";
import React from "react";

interface ErrorBoundaryProps {
  children: React.ReactNode;
  compact?: boolean;
  title?: string;
  onFallbackAction?: () => void;
  fallbackActionLabel?: string;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

/**
 * 渲染容错边界：支持全屏根兜底与局部面板兜底，防止单个面板运行时异常导致整个工作台白屏。
 */
export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    errorMessage: "",
  };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || "界面渲染出现未预期异常",
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error("[StageTTS ErrorBoundary]", error, info.componentStack);
  }

  handleRetry = (): void => {
    this.setState({ hasError: false, errorMessage: "" });
  };

  render(): React.ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }
    const { compact, title, onFallbackAction, fallbackActionLabel } = this.props;
    return (
      <div
        className={`flex items-center justify-center bg-[#161616] p-6 text-[12px] text-primary ${
          compact ? "h-full w-full" : "h-screen w-screen"
        }`}
      >
        <div className="w-full max-w-md space-y-3 rounded-[4px] border border-white/[0.08] bg-[#222222] p-5">
          <div className="flex items-center gap-2 text-[13px] font-medium text-status-error">
            <AlertTriangle className="h-4 w-4 shrink-0" strokeWidth={1.6} />
            <span>{title ?? "界面渲染异常"}</span>
          </div>
          <p className="break-words rounded-[4px] bg-[#181818] p-2.5 font-mono text-[11px] text-secondary">
            {this.state.errorMessage}
          </p>
          <div className="flex justify-end gap-2 pt-1">
            {onFallbackAction && (
              <button
                type="button"
                onClick={() => {
                  this.handleRetry();
                  onFallbackAction();
                }}
                className="h-7 rounded-[4px] bg-[#3A6EA5] px-3 text-[12px] font-medium text-white transition-colors hover:bg-[#467DB8]"
              >
                {fallbackActionLabel ?? "返回默认视图"}
              </button>
            )}
            <button
              type="button"
              onClick={this.handleRetry}
              className="flex h-7 items-center gap-1.5 rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] px-3 text-[12px] text-primary transition-colors hover:bg-[#363636]"
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span>重试渲染</span>
            </button>
            {!compact && (
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="h-7 rounded-[4px] bg-[#3A6EA5] px-3 text-[12px] font-medium text-white transition-colors hover:bg-[#467DB8]"
              >
                刷新页面
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }
}
