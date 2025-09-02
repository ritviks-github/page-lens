document.getElementById('askBtn').addEventListener('click', async () => {
  const askBtn = document.getElementById('askBtn');
  const question = document.getElementById('question').value;
  const answerBox = document.getElementById('answer');

  if (!question.trim()) {
    answerBox.innerText = "⚠️ Please enter a question.";
    return;
  }

  // Change button state
  askBtn.disabled = true;
  askBtn.innerText = "Fetching results...";

  try {
    // Get page content from active tab
    let [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

    const [{ result: pageContent }] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => document.body.innerText
    });

    // Send data to backend
    const response = await fetch('http://localhost:8000/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ page_content: pageContent, question: question })
    });

    const data = await response.json();
    answerBox.innerText = data.answer || "No answer received.";
  } catch (err) {
    console.error(err);
    answerBox.innerText = "❌ Error fetching results. Check console/logs.";
  }

  // Reset button state
  askBtn.disabled = false;
  askBtn.innerText = "Ask";
});
