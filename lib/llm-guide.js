export const GUIDES = {
  openrouter: {
    plan: "No subscription needed. OpenRouter uses prepaid credits.",
    pricing: "https://openrouter.ai/models",
    steps: [
      ["Sign up at", "openrouter.ai", "https://openrouter.ai/", "(Google or GitHub sign-in works)."],
      ["Add credits at", "Credits", "https://openrouter.ai/settings/credits", "(not needed for “free” models)."],
      ["Open", "Keys", "https://openrouter.ai/settings/keys", "and create a new key. Give it a name. A credit limit and expiration are optional."],
      ["Copy the key (shown only once) and paste it here, or just click “Connect with OpenRouter” in this panel."],
    ],
    notes: ["Free models often log prompts. Don't use them for confidential data."],
  },
  openai: {
    plan: "ChatGPT Plus, Pro or Team does not include API access.",
    pricing: "https://openai.com/api/pricing/",
    steps: [
      ["Sign in at", "platform.openai.com", "https://platform.openai.com/", "(your ChatGPT login works)."],
      ["Add a payment method and credit at", "Billing", "https://platform.openai.com/settings/organization/billing/overview"],
      ["Open", "API keys", "https://platform.openai.com/api-keys", "and click “Create new secret key”. Keep “Owned by: You”, give it a name and choose a project (Default project is fine)."],
      ["Copy the key (shown only once) and paste it here."],
    ],
    notes: [],
  },
  claude: {
    plan: "Claude Pro, Max or Team does not include API access.",
    pricing: "https://www.anthropic.com/pricing#api",
    steps: [
      ["Sign up for a Claude Console account at", "platform.claude.com", "https://platform.claude.com/", "(separate from a claude.ai subscription)."],
      ["Buy credits at", "Billing", "https://platform.claude.com/settings/billing"],
      ["Open", "API keys", "https://platform.claude.com/settings/keys", "and click “Create key”. Give it a name, choose an expiration and set “Linked account” to yourself."],
      ["Copy the key (shown only once) and paste it here."],
    ],
    notes: [],
  },
  gemini: {
    plan: "No subscription needed. The free tier needs no card.",
    pricing: "https://ai.google.dev/gemini-api/docs/pricing",
    steps: [
      ["Sign in at", "aistudio.google.com", "https://aistudio.google.com/", "with a Google account."],
      ["Open", "API keys", "https://aistudio.google.com/apikey", "and click “Create API key”."],
      ["Choose the project for the key. New accounts get a default project. If you already use Google Cloud, first open Projects, click “Import projects” and pick one."],
      ["Copy the key and paste it here."],
    ],
    notes: ["On the free tier, Google may use your prompts and answers to improve its products. Use a billed project for confidential data."],
  },
  qwen: {
    plan: "No subscription needed. New users get a free quota (about 1M tokens per model, valid 90 days).",
    pricing: "https://www.alibabacloud.com/help/en/model-studio/model-pricing",
    steps: [
      ["Create an Alibaba Cloud account at", "alibabacloud.com", "https://www.alibabacloud.com/", "and complete your account information."],
      ["Open", "Model Studio", "https://modelstudio.console.alibabacloud.com/ap-southeast-1", "and agree to the service terms to activate it and get the free quota."],
      ["Open", "API Key", "https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/api-key", "and click “Create API Key”. Keep the default workspace and permissions “All”, then click OK."],
      ["Copy the key (shown only once) and paste it here."],
    ],
    notes: ["To avoid charges after the free quota, turn on “Free Quota Only” in the Model Studio console."],
  },
  compatible: {
    plan: "With LM Studio it is free and private: the model runs on your own computer, so nothing leaves it. Only Local AI can receive your expression values and sample IDs. Needs a fairly strong computer (16 GB of memory or more).",
    steps: [
      ["Install", "LM Studio Bionic", "https://lmstudio.ai/bionic", "and open it."],
      ["Download a model that reads images (marked as vision), for example Gemma 4 or Qwen3-VL."],
      ["Open LM Studio Bionic's Settings → Local Model API. Switch the server on and turn on “Enable CORS”. (Older LM Studio versions: Developer tab → “Start server”, then Server Settings → “Enable CORS”.)"],
      ["Here, keep the address http://localhost:1235/v1 (if LM Studio Bionic shows another address, use that one), then pick your model."],
    ],
    notes: ["If you switched on “Require Authentication”, paste the LM Studio Bionic API token as the key. Chrome or Edge may ask to allow access to devices on your local network: click Allow."],
    org: {
      title: "Using your organization's AI or another local model server",
      steps: [
        "Get the server address (it usually ends in /v1) and, if needed, an API key from your IT team or the server's settings. The server must be OpenAI-compatible and allow requests from this site (CORS).",
        "Here, replace http://localhost:1235/v1 with that address and paste the key in API key.",
        "Click Check key, then pick a model or use Find working models.",
        "Only tick “This server is approved for patient data at my institution” if your institution has approved it. Otherwise, patient-level data stay on your computer.",
      ],
    },
  },
};
