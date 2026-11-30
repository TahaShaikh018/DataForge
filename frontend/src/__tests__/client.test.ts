import { describe, it, expect } from 'vitest';
import { api } from '../api/client';

describe('API Client Utility Tests', () => {
  it('generates valid download URLs for artifacts', () => {
    const url = api.getArtifactDownloadUrl('ds_test123', 'prep_abc456', 'dataset_manifest.json');
    expect(url).toBe('/api/datasets/ds_test123/preparations/prep_abc456/download/dataset_manifest.json');
  });

  it('encodes special characters in download URL filenames', () => {
    const url = api.getArtifactDownloadUrl('ds_test123', 'prep_abc456', 'pipeline code.py');
    expect(url).toBe('/api/datasets/ds_test123/preparations/prep_abc456/download/pipeline%20code.py');
  });
});
