import React, { useState } from 'react';
import { ChevronLeft, ChevronRight, Search } from 'lucide-react';

interface DataGridProps {
  columns: string[];
  data: Record<string, any>[];
  pageSize?: number;
  totalRows?: number;
  onSelectRow?: (row: Record<string, any>) => void;
}

export const DataGrid: React.FC<DataGridProps> = ({ columns, data, pageSize = 15, totalRows, onSelectRow }) => {
  const [currentPage, setCurrentPage] = useState(1);
  const [filterQuery, setFilterQuery] = useState('');
  const [selectedRowIndex, setSelectedRowIndex] = useState<number | null>(null);

  if (!data || data.length === 0) {
    return (
      <div style={{ padding: '24px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '12px' }}>
        No tabular records available to display.
      </div>
    );
  }

  const filteredData = filterQuery
    ? data.filter((row) =>
        columns.some((col) => {
          const val = row[col];
          return val !== null && val !== undefined && String(val).toLowerCase().includes(filterQuery.toLowerCase());
        })
      )
    : data;

  const totalPages = Math.ceil(filteredData.length / pageSize) || 1;
  const startIndex = (currentPage - 1) * pageSize;
  const currentRecords = filteredData.slice(startIndex, startIndex + pageSize);

  const handleRowClick = (idx: number, row: Record<string, any>) => {
    setSelectedRowIndex(idx);
    if (onSelectRow) onSelectRow(row);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ position: 'relative', width: '240px' }}>
          <Search size={14} style={{ position: 'absolute', left: '8px', top: '9px', color: 'var(--text-dim)' }} />
          <input
            type="text"
            className="form-input"
            placeholder="Search records..."
            style={{ paddingLeft: '28px', height: '30px', fontSize: '11px' }}
            value={filterQuery}
            onChange={(e) => {
              setFilterQuery(e.target.value);
              setCurrentPage(1);
            }}
          />
        </div>
        <div style={{ fontSize: '11px', color: 'var(--text-dim)' }}>
          Showing {filteredData.length} of {data.length} preview rows
        </div>
      </div>

      <div className="table-container" style={{ maxHeight: '450px', overflowY: 'auto' }}>
        <table className="workstation-table">
          <thead>
            <tr>
              <th style={{ width: '40px', textAlign: 'center' }}>#</th>
              {columns.map((col) => (
                <th key={col}>{col}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {currentRecords.map((row, idx) => {
              const globalIdx = startIndex + idx;
              const isSelected = selectedRowIndex === globalIdx;

              return (
                <tr
                  key={globalIdx}
                  className={isSelected ? 'selected' : ''}
                  onClick={() => handleRowClick(globalIdx, row)}
                  style={{ cursor: onSelectRow ? 'pointer' : 'default' }}
                >
                  <td style={{ color: 'var(--text-dim)', fontSize: '11px', fontWeight: 600, textAlign: 'center' }}>
                    {globalIdx + 1}
                  </td>
                  {columns.map((col) => {
                    const val = row[col];
                    const isNull = val === null || val === undefined;
                    return (
                      <td key={col}>
                        {isNull ? <span className="null-value">null</span> : String(val)}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '11px', color: 'var(--text-muted)' }}>
        <span>
          Page {currentPage} of {totalPages}
          {totalRows && totalRows > data.length ? ` (Dataset total: ${totalRows.toLocaleString()} rows)` : ''}
        </span>
        {totalPages > 1 && (
          <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
            <button
              className="btn btn-secondary"
              style={{ height: '26px', padding: '0 8px', fontSize: '11px' }}
              disabled={currentPage === 1}
              onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
            >
              <ChevronLeft size={13} /> Prev
            </button>
            <button
              className="btn btn-secondary"
              style={{ height: '26px', padding: '0 8px', fontSize: '11px' }}
              disabled={currentPage === totalPages}
              onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
            >
              Next <ChevronRight size={13} />
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
