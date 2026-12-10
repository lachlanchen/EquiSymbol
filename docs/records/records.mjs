const field = id => document.getElementById(id);
const examples = [
  ["Alice put the key in the bag. Ben put the cup in the box.", "Where was the key?"],
  ["Sam painted the bell blue. Emma painted the cup red.", "Which color was the cup?"],
  ["The hat went to Lucy. The book went to Max.", "Who received the hat?"]
];
let worker;
document.querySelectorAll("[data-i]").forEach(button => button.onclick = () => {
  const [record,question] = examples[Number(button.dataset.i)];
  field("record").value = record;
  field("question").value = question;
});
function done(message) {
  field("generate").disabled = false;
  field("status").textContent = message;
}
field("generate").onclick = () => {
  const record = field("record").value.trim(), question = field("question").value.trim();
  if (!record || !question) return done("请填写记录和问题。");
  field("generate").disabled = true;
  field("story").textContent = ""; field("counter").textContent = "";
  field("status").textContent = "正在载入模型并读取记录…";
  if (!worker) {
    worker = new Worker(new URL("../worker.mjs?model=records",import.meta.url),{type:"module"});
    worker.onerror = event => { done(event.message); worker.terminate(); worker = null; };
    worker.onmessage = ({data}) => {
      if (data.type === "ready") field("story").dataset.weights = data.weights;
      if (data.type === "token") {
        field("story").textContent = data.text.trim();
        field("counter").textContent = data.count + " tokens";
      }
      if (data.type === "done") done(data.reason === "eos" ? "模型已输出结束符" : "已到八个词元的上限");
      if (data.type === "error") done(data.message);
    };
  }
  worker.postMessage({action:"start", prompt:record+"\nQuestion: "+question+"\nAnswer:",temperature:1,seed:1});
};
