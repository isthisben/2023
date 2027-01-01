"""Small deterministic tests for credit, rotation, parser and frozen-stage gates."""
from grade import predict,drop_answer
from metrics import choice_letter,drop_score,gsm_strict
from wasi import code_only
from unittest import TestCase,main
class Controls(TestCase):
    def test_rotation(self):
        for letters in ('AB','ABCD'):
            n=len(letters)
            for i,key in enumerate(letters):
                views=[dict(answer=letters[(i-k)%n],logits=[3*int((j+k)%n==i) for j in range(n)]) for k in range(n)]
                self.assertEqual(predict(views,letters,'cycle'),(key,key,key))
                if n==2:self.assertEqual(predict(views,letters,'swap'),(key,key,key))
        # A conflicting first answer is not overwritten in the diagnostic.
        self.assertEqual(predict([dict(answer='A',logits=[1,0]),dict(answer='A',logits=[5,0])],'AB','swap'),('B','A','A'))
        self.assertEqual(predict([dict(answer='The',logits=[0,1])],'AB','direct'),('B','B',None))
    def test_letter(self):
        for raw in ('A\nB','(A)\n(B)','**Answer: D**\nC','Answer: X','A or B','B) or C)',''):
            self.assertIsNone(choice_letter(raw,'ABCD'))
        self.assertEqual(choice_letter('A short reason.\n**Final answer: (D).**','ABCD'),'D')
    def test_short(self):
        self.assertEqual(drop_answer('calculating...\nAnswer: 8','work'),'8')
        self.assertEqual(drop_answer('eight','work'),'')
        self.assertEqual(drop_score('31 | Orange',[['orange','31.0']]),(1,1.0))
        self.assertEqual(drop_score('Packers 8',[['Packers 9']]),(0,0.0))
        self.assertEqual(gsm_strict('#### 2,017\n#### 0'),'2017')
        self.assertIsNone(gsm_strict('2017'))
    def test_fence(self):
        f=chr(96)*3
        self.assertEqual(code_only(f+'text\nExplanation\n'+f+'\n'+f+'python\nreturn 1\n'+f),'return 1\n')
        self.assertEqual(code_only(f+'py\n1\n'+f+'\n'+f+'python\n2\n'+f),'1\n')
        self.assertEqual(code_only(f+'\r\n    return 3\r\n'+f),'    return 3\r\n')
        self.assertEqual(code_only('def a():...'),'def a():...')
        self.assertEqual(code_only(f+'Python\npartial'),'partial')
if __name__=='__main__':main()
