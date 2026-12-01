from analysis.evaluate_reviewed import format_report, summarize

PAIRS = [("fake", "real"), ("real", "real"), ("uncertain", "real"), ("real", "fake")]


def test_summarize_computes_rates():
    s = summarize(PAIRS)
    assert s["reviewed"] == 4
    assert s["uncertain_rate"] == 0.25
    assert s["accuracy_when_decided"] == round(1 / 3, 4)  # 1 of the 3 decided pairs is correct
    assert s["false_alarm_rate"] == round(1 / 3, 4)  # 1 of 3 human-real articles called fake
    assert s["miss_rate"] == 1.0  # the only human-fake article was called real


def test_summarize_with_nothing_reviewed():
    s = summarize([])
    assert s["reviewed"] == 0 and s["accuracy_when_decided"] is None
    assert "No reviewed articles" in format_report(s)


def test_report_warns_when_only_one_class_was_labelled():
    report = format_report(summarize([("fake", "real"), ("real", "real")]))
    assert "Only 'real' labels" in report
    assert "anecdotal" in report
