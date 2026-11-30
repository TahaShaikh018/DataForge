import React, { Component, ErrorInfo, ReactNode } from 'react';
import { AlertOctagon, RotateCcw, Home } from 'lucide-react';

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  error: Error | null;
  errorInfo: ErrorInfo | null;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null,
    errorInfo: null
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error, errorInfo: null };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('DataForge Global Error Boundary Caught:', error, errorInfo);
    this.setState({ errorInfo });
  }

  private handleRetry = () => {
    this.setState({ hasError: false, error: null, errorInfo: null });
  };

  private handleReturnToOverview = () => {
    this.setState({ hasError: false, error: null, errorInfo: null });
    window.location.href = '/dashboard';
  };

  public render() {
    if (this.state.hasError) {
      const isDev = import.meta.env.DEV || process.env.NODE_ENV === 'development';

      return (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            minHeight: '400px',
            padding: '32px 16px',
            width: '100%'
          }}
        >
          <div
            style={{
              background: 'var(--bg-panel)',
              border: '1px solid var(--border-color)',
              borderRadius: 'var(--radius-md)',
              padding: '32px',
              maxWidth: '600px',
              width: '100%',
              textAlign: 'center',
              boxShadow: '0 8px 24px rgba(0, 0, 0, 0.4)'
            }}
          >
            <AlertOctagon
              size={48}
              style={{ color: 'var(--status-risk)', margin: '0 auto 16px' }}
            />
            <h2 style={{ fontSize: '18px', fontWeight: 700, color: 'var(--text-main)', marginBottom: '8px' }}>
              Unable to load this workspace
            </h2>
            <p style={{ fontSize: '13px', color: 'var(--text-muted)', marginBottom: '24px' }}>
              The page encountered an unexpected error during rendering.
            </p>

            <div style={{ display: 'flex', justifyContent: 'center', gap: '12px', marginBottom: '24px' }}>
              <button className="btn btn-primary" onClick={this.handleRetry}>
                <RotateCcw size={14} /> Retry
              </button>
              <button className="btn btn-secondary" onClick={this.handleReturnToOverview}>
                <Home size={14} /> Return to Dashboard
              </button>
            </div>

            {isDev && this.state.error && (
              <div
                style={{
                  textAlign: 'left',
                  background: 'var(--bg-app)',
                  border: '1px solid var(--status-risk-border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '16px',
                  marginTop: '16px',
                  overflowX: 'auto'
                }}
              >
                <div
                  style={{
                    fontSize: '11px',
                    fontWeight: 700,
                    color: 'var(--status-risk)',
                    marginBottom: '8px',
                    textTransform: 'uppercase',
                    letterSpacing: '0.5px'
                  }}
                >
                  Technical Details (Development Diagnostics):
                </div>
                <div className="font-mono" style={{ fontSize: '12px', color: 'var(--text-main)', fontWeight: 600, marginBottom: '6px' }}>
                  {this.state.error.toString()}
                </div>
                {this.state.errorInfo && (
                  <pre
                    className="font-mono"
                    style={{
                      fontSize: '10px',
                      color: 'var(--text-dim)',
                      whiteSpace: 'pre-wrap',
                      maxHeight: '180px',
                      overflowY: 'auto'
                    }}
                  >
                    {this.state.errorInfo.componentStack}
                  </pre>
                )}
              </div>
            )}
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
