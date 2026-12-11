# Pilot testing guide

The goal of the pilot is evidence: where do learners stop, and why? Gather it before adding features.

## Before the pilot

1. Deploy the release and pass **Settings, System Diagnostics, Run release verification** (all five steps).
2. Set `ANALYTICS_PASSWORD` in the Streamlit secrets, so only the team can open **Settings, Project Analytics**.
3. In Project Analytics, click **Reconstruct earlier projects** once, then leave "Include projects from before
   tracking" unticked: the pilot funnel then contains only pilot learners.
4. Note the pilot start date. Use the "Last 7/30 days" filters, or "All time" if the pilot starts on a clean database.

## During the pilot

- Ask learners to bring their own dataset where they can. The "Dataset" filter separates own data, the sample
  dataset and Dataset Lab datasets, and these behave differently.
- Do not help learners past a stage unless they are blocked for more than a few minutes. Note where you helped:
  help hides real drop-off.
- Hold a short weekly review of the funnel: completion rate, the biggest drop, median time to export.

## Reading the funnel

| Question | Where to look |
|---|---|
| Where do learners stop? | "Where projects stopped" and the biggest-drop sentence |
| Is a stage too hard or too long? | "From previous" for that milestone and the median time to reach it |
| Do learners skip stages? | The note on skipped milestones under the table |
| Does the sample dataset hide problems with real data? | Compare the "Own data" and "Sample dataset" filters |

The funnel says where learners stop, not why. For the biggest drop, talk to three to five learners who stopped
there. Useful questions:
- What were you trying to do when you stopped?
- What did you expect to see?
- What would have helped?

## What counts as a milestone

| Milestone | Recorded when |
|---|---|
| Dataset uploaded | A dataset is opened in the Dataset Workspace |
| Roadmap generated | Its project roadmap is shown |
| Cleaning completed | Every column with missing values has a decision, and duplicates have one |
| EDA completed | Both EDA predictions are made in the Project Coach, or key findings are written |
| Feature engineering completed | Every categorical column is encoded and scaling is decided |
| Model trained | The Portfolio Builder's notebook run trained the model, or a model result with a number is recorded |
| Portfolio exported | The repository zip or notebook is downloaded from the Portfolio Builder |

Each milestone is recorded once per project, the first time it is reached. Recording never interrupts a learner;
if a write fails it is logged and retried the next time the learner opens the project.

## After the pilot

Export the funnel as CSV for the period and record, for each stage: the drop-off, its likely cause (from the
interviews), and one proposed change. Choose changes by the size of the drop they address, and measure the funnel
again after each change.
