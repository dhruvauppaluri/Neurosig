import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  fallback: (message: string) => ReactNode;
  onError?: (message: string) => void;
  children: ReactNode;
}

interface State {
  message: string | null;
}

/** Catches render errors (missing model, WebGL failure) and shows a message instead of crashing the page. */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { message: null };

  static getDerivedStateFromError(error: unknown): State {
    return { message: error instanceof Error ? error.message : String(error) };
  }

  componentDidCatch(error: unknown, info: ErrorInfo): void {
    void info;
    const message = error instanceof Error ? error.message : String(error);
    this.props.onError?.(message);
  }

  render(): ReactNode {
    if (this.state.message !== null) return this.props.fallback(this.state.message);
    return this.props.children;
  }
}
