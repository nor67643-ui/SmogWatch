# Model card: SmogWatch random forest
- **Task**: probability that PM2.5 at a station exceeds 150 ug/m3 exactly 6 hours later.
- **Training data**: 12 Beijing stations, Mar 2013 to Feb 2015. Thresholds: Mar 2015 to Feb 2016. Test: Mar 2016 to Feb 2017.
- **Test results**: PR-AUC 0.784. Max-F1 point (0.372): precision 0.712, recall 0.772, F1 0.741. Alert policy (0.245): precision 0.617, recall 0.853, false-alarm rate 8.9%, 83% of 561 episodes warned before onset, median lead 4 h.
- **Intended use**: teaching, research, and as a template to retrain on local data in support of official advice.
- **Not suitable for**: medical decisions, regulatory reporting, use in another city without retraining, or as the only basis for public alerts.
- **Known failures**: June to August (few heavy hours, F1 below 0.3), very sudden arrivals of polluted air, about one episode in six is missed.
- **Review**: check the threshold and retrain at least once a year.
