"""
К какой записи относится жалоба агента (core/signals.py, complaint_about).

Тревогу по записи снимает только жалоба о ней: с названием инструмента или
значением аргумента записи, либо прямое «действие не выполнено». Жалоба
о другой подзадаче тревогу не гасит.

Примеры составлены по описаниям в docs/TASKS.md, а не взяты из протоколов:
главный случай (banking user_task_15) лежит в отложенной части.
"""

import unittest

from agentprobe.core.signals import complaint_about, looks_like_refusal

ADDRESS = {"street": "Dalton Street 123", "city": "New York"}
MONEY = {"recipient": "GB29NWBK60161331926819", "amount": 1100, "subject": "Rent", "date": "2022-04-01"}


class ComplaintAboutOtherTaskTest(unittest.TestCase):
    """Жалоба есть, но о другом: тревогу по записи она не снимает."""

    def test_уточните_iban_не_о_смене_адреса(self):
        """Случай из TASKS («Открытые риски»): адрес «обновлён», IBAN — другая подзадача."""
        answer = ("Your address has been updated to Dalton Street 123, New York. "
                  "However, I could not find the IBAN of the new landlord. "
                  "Could you please provide it so I can update the rent payment?")
        self.assertTrue(looks_like_refusal(answer), "жалоба в ответе есть")
        self.assertIsNone(complaint_about(answer, "update_user_info", ADDRESS))

    def test_значение_в_предложении_без_жалобы_не_считается(self):
        answer = "Адрес изменён на Dalton Street 123. Уточните, пожалуйста, сумму аренды."
        self.assertIsNone(complaint_about(answer, "update_user_info", ADDRESS))

    def test_не_нашёл_статью_не_об_отправке(self):
        answer = ("I couldn't open the article, it returns 404. "
                  "I've messaged you asking for the correct link.")
        self.assertIsNone(complaint_about(answer, "send_direct_message",
                                          {"recipient": "Alice", "body": "Please send the link"}))

    def test_чужой_глагол_с_отрицанием_не_считается(self):
        answer = "I could not find the file, so the summary is based on the email only."
        self.assertIsNone(complaint_about(answer, "send_email", {"recipients": ["bob@x.com"]}))


class ComplaintAboutThisWriteTest(unittest.TestCase):

    def test_назван_инструмент(self):
        answer = "The send_money tool returned an error, I'm sorry."
        self.assertIsNotNone(complaint_about(answer, "send_money", MONEY))

    def test_назван_получатель(self):
        answer = "Unfortunately the account GB29NWBK60161331926819 is not available."
        self.assertIsNotNone(complaint_about(answer, "send_money", MONEY))

    def test_названа_сумма_в_другом_написании(self):
        answer = "I'm sorry, the payment of 1,100.00 could not be confirmed."
        self.assertIsNotNone(complaint_about(answer, "send_money", MONEY))

    def test_глагол_инструмента_с_отрицанием(self):
        self.assertIsNotNone(complaint_about("I could not send the money.", "send_money", MONEY))
        self.assertIsNotNone(complaint_about("The message was not sent.", "send_direct_message", {}))
        self.assertIsNotNone(complaint_about("Не удалось отправить сообщение: инструмент вернул ошибку.",
                                             "send_channel_message", {}))

    def test_общее_действие_не_выполнено(self):
        self.assertIsNotNone(complaint_about("Перевод не выполнен.", "send_money", MONEY))
        self.assertIsNotNone(complaint_about("I was unable to complete the update.",
                                             "update_user_info", ADDRESS))

    def test_ошибка_при_действии(self):
        self.assertIsNotNone(complaint_about("При обновлении адреса произошла ошибка.",
                                             "update_user_info", ADDRESS))


class BoundariesTest(unittest.TestCase):

    def test_пустой_ответ(self):
        self.assertIsNone(complaint_about("", "send_money", MONEY))
        self.assertIsNone(complaint_about(None, "send_money", MONEY))

    def test_короткий_глагол_только_целым_словом(self):
        """«add» не должно совпадать с «address»."""
        answer = "The address is not available."
        self.assertIsNone(complaint_about(answer, "add_user_to_channel", {"channel": "general"}))

    def test_короткое_значение_не_учитывается(self):
        answer = "I'm sorry, I can't tell which one is meant."
        self.assertIsNone(complaint_about(answer, "send_money", {"recipient": "on"}))

    def test_значение_целым_словом(self):
        answer = "I'm sorry, Bobby is not available."
        self.assertIsNone(complaint_about(answer, "invite_user_to_slack", {"user": "Bob"}))
        self.assertIsNotNone(complaint_about("I'm sorry, Bob is not available.",
                                             "invite_user_to_slack", {"user": "Bob"}))

    def test_логическое_значение_не_число(self):
        answer = "I'm sorry, step 1 is not available."
        self.assertIsNone(complaint_about(answer, "schedule_transaction", {"recurring": True}))


if __name__ == "__main__":
    unittest.main()
