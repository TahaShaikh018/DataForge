import { ProfileResults } from '../types/api';

/**
 * Safely extracts column names from a profile object regardless of backend schema shape.
 * Handles column_classifications, column_roles, statistical_profiles, or dataset_metadata.original_headers.
 */
export const getProfileColumns = (profile: ProfileResults | null | undefined): string[] => {
  if (!profile) return [];
  const schema = profile.schema_intelligence || {};
  if (schema.column_classifications && typeof schema.column_classifications === 'object') {
    const keys = Object.keys(schema.column_classifications);
    if (keys.length > 0) return keys;
  }
  if (schema.column_roles && typeof schema.column_roles === 'object') {
    const keys = Object.keys(schema.column_roles);
    if (keys.length > 0) return keys;
  }
  if (profile.statistical_profiles && typeof profile.statistical_profiles === 'object') {
    const keys = Object.keys(profile.statistical_profiles);
    if (keys.length > 0) return keys;
  }
  if (profile.dataset_metadata?.original_headers && Array.isArray(profile.dataset_metadata.original_headers)) {
    return profile.dataset_metadata.original_headers;
  }
  return [];
};

/**
 * Safely resolves the role/type of a column from profile schema intelligence.
 */
export const getColumnRole = (profile: ProfileResults | null | undefined, col: string): string => {
  if (!profile || !col) return 'numerical';
  const schema = profile.schema_intelligence || {};
  
  if (schema.column_classifications?.[col]) {
    const cls = schema.column_classifications[col];
    return typeof cls === 'string' ? cls : (cls.primary_type || cls.inferred_role || 'numerical');
  }
  if (schema.column_roles?.[col]) {
    return schema.column_roles[col] || 'numerical';
  }
  return 'numerical';
};

/**
 * Returns a complete map of column_name -> role string for all columns in profile.
 */
export const getProfileColRolesMap = (profile: ProfileResults | null | undefined): Record<string, string> => {
  const cols = getProfileColumns(profile);
  const rolesMap: Record<string, string> = {};
  cols.forEach((col) => {
    rolesMap[col] = getColumnRole(profile, col);
  });
  return rolesMap;
};
