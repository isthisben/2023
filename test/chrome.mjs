import { chromium } from "playwright";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

// All tests use a fresh, isolated Chrome profile and one reviewed local document.
export async function inChrome(file,run,{width=1440,height=900,log=true,hash="",mobile=false,before}={}){
  const url=pathToFileURL(resolve(file)).href;
  const browser=await chromium.launch({
    channel:"chrome",headless:true,chromiumSandbox:true,
    ignoreDefaultArgs:["--enable-unsafe-swiftshader"],
    args:["--disable-background-networking","--no-first-run","--disable-component-update"],
  });
  const denied=[];
  try {
    const context=await browser.newContext({
      acceptDownloads:false,serviceWorkers:"block",offline:true,
      viewport:{width,height},deviceScaleFactor:1,isMobile:mobile,hasTouch:mobile,
    });
    await context.route("**/*",route=>{
      const req=route.request();
      if(req.url()===url && req.isNavigationRequest() && req.method()==="GET")return route.continue();
      denied.push(req.url().slice(0,100));
      return route.abort();
    });
    const page=await context.newPage();
    if(log)page.on("console",ev=>console.log(ev.text().slice(0,600)));
    page.on("pageerror",e=>console.error("Page error",String(e).slice(0,500)));
    page.on("crash",()=>console.error("Chrome renderer crashed"));
    if(before)await before(page,browser);
    const start=Date.now();
    await page.goto(url+hash,{waitUntil:"commit",timeout:60_000});
    await run(page,start,denied,browser);
    if(denied.length)throw Error("Unexpected requests "+denied.join(", "));
  }finally{await browser.close();}
}
