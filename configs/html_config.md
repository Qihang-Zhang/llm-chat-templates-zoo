<style>
:root {
    --bos-bg: #ffe8ba;
    --eos-bg: #ffd0c8;
    --chip-bg: #eef2f7;
    --chip-text: #0f172a;
    --role-system-bg: #dbe4ff;
    --role-system-text: #27346b;
    --role-user-bg: #d7f5d1;
    --role-user-text: #1b4d2d;
    --role-assistant-bg: #ffd6dd;
    --role-assistant-text: #8b1d3f;
    --table-border: #e2e8f0;
    --bos-row-bg: #fff2d3;
    --eos-row-bg: #ffe4df;
    --role-row-bg: #f9f5f7;
}

@media (prefers-color-scheme: dark) {
    :root {
        --bos-bg: #4a3a16;
        --eos-bg: #4b1f1c;
        --chip-bg: #2a3246;
        --chip-text: #f1f5f9;
        --role-system-bg: #273b8a;
        --role-system-text: #e0e7ff;
        --role-user-bg: #1f4b33;
        --role-user-text: #dcfce7;
        --role-assistant-bg: #7a1f3a;
        --role-assistant-text: #ffe4e6;
        --table-border: #3b4254;
        --bos-row-bg: #382d12;
        --eos-row-bg: #351a18;
        --role-row-bg: #2c1e24;
    }
}

.bos { background-color: var(--bos-bg); }
.eos { background-color: var(--eos-bg); }
.token-chip {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 6px;
    background: var(--chip-bg);
    color: var(--chip-text);
    font-family: monospace;
    font-size: 0.9rem;
}
.role-chip {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    /* margin-right: 8px; */
    font-size: 0.8rem;
}
.role-chip.system { background: var(--role-system-bg); color: var(--role-system-text); }
.role-chip.user { background: var(--role-user-bg); color: var(--role-user-text); }
.role-chip.assistant { background: var(--role-assistant-bg); color: var(--role-assistant-text); }
.message-row { margin-bottom: 6px; }
.message-content { font-size: 0.95rem; }
.token-table { width: 100%; border-collapse: collapse; }
.token-table th, .token-table td {
    padding: 6px 8px;
    border-bottom: 1px solid var(--table-border);
    font-family: monospace;
}
.token-table tr.bos { background-color: var(--bos-row-bg); }
.token-table tr.eos { background-color: var(--eos-row-bg); }
.token-table tr.role { background-color: var(--role-row-bg); }
</style>
