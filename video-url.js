// Runs in a short-lived dedicated worker with its own network policy.
// No files, frames or transcripts enter this worker.
import {validateURL, videoPage} from './video.js';

const request = url => fetch(url, {
  mode:'cors', credentials:'omit', cache:'no-store', referrerPolicy:'no-referrer', redirect:'error'
});

function mp4(variant) {
  if ((variant.content_type || variant.type) !== 'video/mp4') return false;
  let url;
  try { url = new URL(variant.url || variant.src); } catch { return false; }
  return url.protocol === 'https:' && url.host === 'video.twimg.com' && !url.username && !url.password &&
    /\.mp4$/i.test(url.pathname);
}

function videoURL(post, number) {
  // X numbers attachments from one, including photos. Without a suffix,
  // read only the first video. Never follow URLs from post text or cards.
  const media = post.mediaDetails || [];
  const item = number ? media[number-1] : media.find(m => m.type === 'video');
  const variants = item?.type === 'video' ? item.video_info?.variants : null;
  const fallback = (!number || number === 1) && !media.length ? post.video?.variants : null;
  const choices = (variants || fallback || []).filter(mp4);
  // The compact response can omit bitrates, but includes dimensions in the path.
  function quality(v) {
    const size = (v.url || v.src).match(/\/(\d+)x(\d+)\//);
    return v.bitrate || (size ? Number(size[1])*Number(size[2]) : 0);
  }
  const best = choices.sort((a,b) => quality(b)-quality(a))[0];
  return best?.url || best?.src;
}

self.onmessage = async ({data}) => {
  const unavailable = 'This site may block browser access (CORS). Try a direct HTTPS video without redirects, or choose a file on this device.';
  const notVideo = 'This link needs to point directly to a video file. For a webpage or stream, choose a local video instead.';
  let message = unavailable;
  try {
    let url = validateURL(data);
    const post = videoPage(url);
    if (post?.error) {
      self.postMessage({type:'error', message:post.error});
      return;
    }
    if (post) {
      message = 'Couldn’t find this X post. It may be private, deleted or temporarily unavailable.';
      // Share only the numeric post ID. Drop usernames and all query parameters.
      const lookup = await request('https://react-tweet.vercel.app/api/tweet/'+post.id);
      if (!lookup.ok) throw new Error();
      const {data:tweet} = await lookup.json();
      if (tweet?.id_str !== post.id) throw new Error();
      message = 'No playable MP4 video found on this X post. Try another post or choose a local video.';
      url = videoURL(tweet,post.number);
      if (!url) throw new Error();
      message = 'Couldn’t load the video from X. Try another post or choose a local video.';
    }
    const response = await request(url);
    if (!response.ok || !response.body) throw new Error();
    const type = (response.headers.get('Content-Type') || '').split(';')[0].trim();
    if (type && !/^(video\/|application\/(octet-stream|mp4|ogg)$)/i.test(type)) {
      message = notVideo;
      throw new Error();
    }
    const size = Number(response.headers.get('Content-Length'));
    let bytes = 0, last = -Infinity;
    // Stream into a transient Blob without a second full JS copy of the file.
    const stream = response.body.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        bytes += chunk.byteLength;
        if (performance.now() - last >= 200) {
          self.postMessage({type:'progress', fraction:size > 0 ? Math.min(.99, bytes / size) : null});
          last = performance.now();
        }
        controller.enqueue(chunk);
      }
    }));
    const blob = await new Response(stream, {headers:{'Content-Type':type}}).blob();
    self.postMessage({type:'progress', fraction:1});
    self.postMessage({type:'done', blob});
  } catch {
    // Browser errors can include the URL or its private query parameters.
    self.postMessage({type:'error', message});
  }
};
