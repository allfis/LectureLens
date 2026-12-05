const timers = {};
onmessage = (e) => {
  const { cmd, id, ms } = e.data || {};
  clearInterval(timers[id]);
  delete timers[id];
  if (cmd === "start") timers[id] = setInterval(() => postMessage(id), Math.max(100, ms | 0));
};
