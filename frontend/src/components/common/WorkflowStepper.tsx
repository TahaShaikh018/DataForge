import React from 'react';
import { Check } from 'lucide-react';

export interface Step {
  id: number;
  label: string;
  sublabel: string;
}

interface WorkflowStepperProps {
  currentStep: number;
  steps?: Step[];
}

const DEFAULT_STEPS: Step[] = [
  { id: 1, label: 'Analyze', sublabel: 'Scan & detect issues' },
  { id: 2, label: 'Plan', sublabel: 'Create cleaning strategy' },
  { id: 3, label: 'Review', sublabel: 'Validate actions' },
  { id: 4, label: 'Execute', sublabel: 'Apply changes' },
];

export const WorkflowStepper: React.FC<WorkflowStepperProps> = ({ currentStep, steps = DEFAULT_STEPS }) => {
  return (
    <div style={{
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      background: 'var(--bg-panel)',
      border: '1px solid var(--border-color)',
      borderRadius: 'var(--radius-md)',
      padding: '12px 20px',
      marginBottom: '16px'
    }}>
      {steps.map((step, idx) => {
        const isCompleted = step.id < currentStep;
        const isActive = step.id === currentStep;

        return (
          <React.Fragment key={step.id}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
              <div style={{
                width: '26px',
                height: '26px',
                borderRadius: '50%',
                background: isCompleted ? '#10b981' : isActive ? '#000000' : 'transparent',
                color: isCompleted ? '#ffffff' : isActive ? '#ffffff' : 'var(--text-dim)',
                border: isCompleted ? '1px solid #10b981' : isActive ? '1px solid #000000' : '1px solid var(--border-color)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: '12px',
                fontWeight: 700,
                flexShrink: 0
              }}>
                {isCompleted ? <Check size={14} /> : step.id}
              </div>
              <div style={{ display: 'flex', flexDirection: 'column' }}>
                <span style={{
                  fontSize: '12px',
                  fontWeight: isActive || isCompleted ? 700 : 500,
                  color: isActive || isCompleted ? 'var(--text-main)' : 'var(--text-dim)',
                  lineHeight: 1.2
                }}>
                  {step.label}
                </span>
                <span style={{ fontSize: '10px', color: 'var(--text-dim)', marginTop: '2px' }}>
                  {step.sublabel}
                </span>
              </div>
            </div>

            {idx < steps.length - 1 && (
              <div style={{
                flex: 1,
                height: '1px',
                background: isCompleted ? 'var(--accent-primary)' : 'var(--border-color)',
                margin: '0 16px'
              }} />
            )}
          </React.Fragment>
        );
      })}
    </div>
  );
};
