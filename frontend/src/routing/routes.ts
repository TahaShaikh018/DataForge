import {
  LayoutDashboard,
  Upload,
  Database,
  ShieldCheck,
  Wrench,
  BarChart2,
  Cpu,
  CheckCircle2,
  Download,
  GitBranch,
  History,
  LucideIcon
} from 'lucide-react';

export interface RouteConfig {
  id: string;
  path: string;
  label: string;
  icon: LucideIcon;
  section: 'WORKSPACE' | 'ACTIVE DATASET' | 'ANALYSIS & PREP' | 'GOVERNANCE';
  requiresDataset: boolean;
}

export const ROUTES: RouteConfig[] = [
  {
    id: 'dashboard',
    path: '/dashboard',
    label: 'Dashboard',
    icon: LayoutDashboard,
    section: 'WORKSPACE',
    requiresDataset: false
  },
  {
    id: 'ingest',
    path: '/ingest',
    label: 'Ingest Dataset',
    icon: Upload,
    section: 'WORKSPACE',
    requiresDataset: false
  },
  {
    id: 'overview',
    path: '/overview',
    label: 'Overview & Schema',
    icon: Database,
    section: 'ACTIVE DATASET',
    requiresDataset: true
  },
  {
    id: 'quality',
    path: '/quality',
    label: 'Data Quality',
    icon: ShieldCheck,
    section: 'ACTIVE DATASET',
    requiresDataset: true
  },
  {
    id: 'cleaning',
    path: '/cleaning',
    label: 'Cleaning Review',
    icon: Wrench,
    section: 'ACTIVE DATASET',
    requiresDataset: true
  },
  {
    id: 'eda',
    path: '/eda',
    label: 'EDA Insights',
    icon: BarChart2,
    section: 'ANALYSIS & PREP',
    requiresDataset: true
  },
  {
    id: 'ml-preparation',
    path: '/ml-preparation',
    label: 'ML Preparation',
    icon: Cpu,
    section: 'ANALYSIS & PREP',
    requiresDataset: true
  },
  {
    id: 'prep-gate',
    path: '/prep-gate',
    label: 'Prep Gate',
    icon: CheckCircle2,
    section: 'ANALYSIS & PREP',
    requiresDataset: true
  },
  {
    id: 'exports',
    path: '/exports',
    label: 'Export Center',
    icon: Download,
    section: 'ANALYSIS & PREP',
    requiresDataset: true
  },
  {
    id: 'audit',
    path: '/audit',
    label: 'Lineage & Audit',
    icon: GitBranch,
    section: 'GOVERNANCE',
    requiresDataset: true
  },
  {
    id: 'history',
    path: '/history',
    label: 'Prep History',
    icon: History,
    section: 'GOVERNANCE',
    requiresDataset: true
  }
];
