importScripts('xcc.js');
onmessage=async e=>{const id=e.data.id;try{postMessage({id,r:await runC(e.data.src,e.data.opts)})}catch(x){postMessage({id,r:{phase:'internal',out:'',err:String(x&&x.message||x)}})}};
