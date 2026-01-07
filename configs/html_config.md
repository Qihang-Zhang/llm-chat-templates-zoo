<style>
.bos { background-color: #fff7d6; }
.eos { background-color: #ffe3e0; }
.token-chip {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 6px;
    background: #f3f4f6;
    font-family: monospace;
    font-size: 0.9rem;
}
.role-chip {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    margin-right: 8px;
    font-size: 0.8rem;
    text-transform: capitalize;
}
.role-chip.system { background: #dbeafe; color: #1e3a8a; }
.role-chip.user { background: #dcfce7; color: #166534; }
.role-chip.assistant { background: #ffe4e6; color: #9f1239; }
.message-row { margin-bottom: 6px; }
.message-content { font-size: 0.95rem; }
.token-table { width: 100%; border-collapse: collapse; }
.token-table th, .token-table td { padding: 6px 8px; border-bottom: 1px solid #e5e7eb; font-family: monospace; }
.token-table tr.bos { background-color: #fffaf0; }
.token-table tr.eos { background-color: #fff0ed; }
</style>