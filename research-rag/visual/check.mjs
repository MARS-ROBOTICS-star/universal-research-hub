import { JSDOM } from 'jsdom';
import {readFileSync} from 'node:fs';
const dom = new JSDOM('<!doctype html><html><body></body></html>');
globalThis.window = dom.window;
globalThis.document = dom.window.document;
const {default:mermaid} = await import('mermaid');
mermaid.initialize({startOnLoad:false, securityLevel:'strict'});
let bad = [];
const diagrams=JSON.parse(readFileSync(0,'utf8'));
for (const [index,source] of diagrams.entries()) {
  try {
    if (!await mermaid.parse(source,{suppressErrors:true})) bad.push(index+1);
  } catch { bad.push(index+1); }
}
process.stdout.write(JSON.stringify(bad));
dom.window.close();
