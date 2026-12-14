const vscode = require('vscode');
const path = require('node:path');
const { execFile } = require('node:child_process');
const { promisify } = require('node:util');

exports.activate = context => {
    const ws = vscode.workspace;
    context.subscriptions.push(ws.onDidChangeNotebookDocument(async event => {
        const doc = event.notebook;
        const root = ws.getWorkspaceFolder(doc.uri);
        if (!ws.isTrusted || !root || doc.uri.scheme !== 'file' ||
            doc.uri.fsPath !== path.join(root.uri.fsPath, 'DroidClue-Colab.ipynb')) return;

        for (const {cell, executionSummary} of event.cellChanges) {
            if (executionSummary?.success === undefined ||
                !cell.document.getText().includes('# DroidClue local sync')) continue;
            try {
                if (!executionSummary.success) throw Error('Export failed. Previous results retained.');
                const html = cell.outputs.flatMap(o => o.items).find(i => i.mime === 'text/html');
                const hash = html && Buffer.from(html.data).toString().match(/droidclue:([a-f0-9]{64}):/);
                if (!hash) throw Error('Export has no transfer output.');
                if (!await doc.save()) throw Error('Notebook autosave failed.');
                const {stdout} = await promisify(execFile)('python.exe',
                    ['-I', context.asAbsolutePath('sync.py'), doc.uri.fsPath, hash[1]],
                    {cwd: context.extensionPath, windowsHide: true});
                vscode.window.showInformationMessage(stdout.trim());
            } catch (error) {
                vscode.window.showErrorMessage('DroidClue sync failed: ' + (error.stderr || error.message).trim());
            }
        }
    }));
};
